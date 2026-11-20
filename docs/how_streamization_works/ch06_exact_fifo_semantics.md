# Chapter 6 — Exact FIFO semantics: lookahead, warm-up, flush, steady state

[← Table of contents](table_of_content.md) · 中文版：[ch06_exact_fifo_semantics_zh.md](ch06_exact_fifo_semantics_zh.md) · Next: [Chapter 7 — Pipeline and data structures](ch07_pipeline_and_data_structures.md)

## Goal

* State this repo's streaming contract precisely: every node with memory is a FIFO initialised with its left padding that emits only fully-determined frames.
* Know, for every `Kind`, the number of frames `N(T)` emitted after `T` network-input frames, and how the state sizes (init / steady / max) follow from `N(T)`.
* Understand lookahead and warm-up, why `flush()` must let every layer add *its own* right padding, why the result does not depend on how the input is chunked, and the steady-state theorem: with a hop that is a multiple of `min_hop`, per-call shapes are constant.
* Tell the **keeping** buffer (carried between calls) from the **working** buffer (peak within one call).

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md) (`S, a, b`, the anchor, lookahead), [Chapter 4](ch04_multipath_alignment.md) (delay lines), [Chapter 5](ch05_fractional_rates_and_min_hop.md) (`min_hop`, the states of transposed convs and crops).

## 1. Concept

### 1.1 The contract (README "Semantics")

A **node with memory** is one whose output needs frames delivered by *earlier* calls: windows (conv, pool, `F.pad`), merge points that need a delay line, transposed convs, crops, RNNs. Every such node keeps an **input FIFO**, initialised with the layer's **left padding** — `pl` frames of 0 for conv / average pool / `F.pad`, `pl` frames of `−inf` for max-pooling (with an all-negative input, 0 would be the wrong maximum). On every call it appends the new frames to the FIFO, emits every output frame that is **fully determined** by what it has seen so far, and keeps the rest for next time.

"Fully determined" is chapter 3's condition: output frame `j` needs network input up to `j·S + b`; once that frame has arrived, output frame `j` can be computed, identical to what offline computes. Nothing is ever recomputed and nothing is guessed; that is why streaming is exact for every way of chunking the input.

### 1.2 How many frames has a node emitted? `N(T)`

Let `T` be the total number of network-input frames fed so far, `N(T)` the number of frames a node has emitted so far, and `N_in(T)` the number its input node has emitted. The `analyze()`' second pass `_pass_counts` (`analysis.py:189-271`) computes every node's `N(T)` for `T = 0, 1, …, T_max` and stores it as a NumPy array; `T_max` is the simulation length, chosen by a heuristic to be long enough that steady state has usually been reached (chapter 11; this is **not guaranteed**, see "`T_max` is not guaranteed to be in steady state" in §2 for exceptions). It goes through the nodes in topological order, with one rule per `Kind` that derives `N` from the input's `N_in`.

**The table's third column: states and `frames(T)`.** A node with memory (§1.1) has to keep what it could not use up on this call but will need on the next; that is its **state**: a tensor the streaming graph hands out at the end of a call and takes back at the next one (`forward(x_chunk, *states) -> (y_chunk, *new_states)`, chapter 1). A window's FIFO is one kind of state (role `fifo`), chapter 4's delay line another (role `sync`). Apart from an RNN's `h` / `c` (fixed size), states have a time axis, and how many frames they hold changes with `T`. The third column is that frame count: "after `T` input frames, how many frames this state holds". The code computes it for every `T` as an array called `frames` (`frames[T]`); for a window, `frames(T) = pl + N_in(T) − s·N(T)`.

| kind | `N(T)` | state and its size |
|---|---|---|
| placeholder (network input) | `T` | — |
| pointwise / layout | `N_in` | — |
| window `(k, s, pl)` | `max(0, (pl + N_in − k_fwd) // s + 1)`, `k_fwd = max(k_eff, s)` | `fifo`: `pl + N_in − s·N` frames; init `pl` frames |
| sync | `min_i N_i` | `sync`: `N_i − N` frames per branch (chapter 4) |
| convT `(k, s, p, op)` | `N1 = s·N_in`, `N2 = max(0, N1 − p)`, `N = max(0, N2 − h)` | `tail` (fixed `tau` frames), `drop` (`max(0, p − N1)` frames still to drop), `hold` (`min(N2, h)` frames) (chapter 5) |
| upsample `f` | `f · N_in` | — |
| crop head `c` | `max(0, N_in − c)` | `drop`: `max(0, c − N_in)` frames still to drop |
| crop tail `c` | `max(0, N_in − c)` | `hold`: `min(N_in, c)` frames |
| rnn | `N_in` | `h` (and `c` for an LSTM): fixed-size hidden state |

**Where the window row comes from.** The FIFO now holds `pl + N_in` frames (`pl` padding frames plus everything the input has delivered). The offline output-length formula `(L − k) // s + 1` applied to it gives the number of output frames that can be computed; each emitted frame consumes `s` frames, and the remaining `pl + N_in − s·N` frames are the FIFO's size. Two details: the formula does **not** include the right padding (that is `flush`'s job, §1.4); and it uses `k_fwd = max(k_eff, s)` instead of `k_eff`, for the reason in exercise E3.

For a chain of windows the simulation equals the closed form `N(T) = max(0, ⌊(T − 1 − b)/S⌋ + 1)` (`tests/test_analysis.py:33-46`): output frame `j` appears when `T − 1 ≥ j·S + b` (the last input frame it needs has arrived), which is exactly the condition of §1.1. Merges, transposed convs and crops have no such simple closed form, so the library always simulates.

**The three sizes of a state** (`_mk_state`, `analysis.py:181-186`):

* `init_frames`: the number of frames before the first call, i.e. how many frames the initial state has to provide (`pl` padding frames for a window; the `p` / `c` frames still to be dropped for a `drop`; 0 otherwise).
* `steady_frames = frames[T_max]`: after warm-up, how many frames are held between calls (assuming `T_max` is already in steady state; see "`T_max` is not guaranteed to be in steady state" in §2 for exceptions).
* `max_frames = frames.max()`: the most frames held at the end of any call; warm-up may exceed steady. It does not count the initial content: `init_frames` need not equal `frames[0]`. For example, `F.pad(x, (4, 0))` can emit its 4 padding frames before any input arrives, so its init is 4 frames while `frames` stays 0.

The bytes are frames × elements per frame × dtype size (`temporal.py:78-92`).

Take the first layer of §3.1's toy model, `_0 = Conv1d(k=3, s=1, pl=1)`. Its input is the network input, so `N_in = T` and `N = max(0, T − 1)`:

```
T          0  1  2  3  4 …
N_in(T)    0  1  2  3  4
N(T)       0  0  1  2  3
frames(T)  1  2  2  2  2     ← 1 + N_in − 1·N
```

init is `pl = 1` frame, steady is `frames[T_max] = 2`, and max is 2 as well, exactly what §3.1 prints: `('s0__0_fifo', 'fifo', 1, 2, 2)`; after every runner call this state has shape `(1, 1, 2)`, whose last dimension is those 2 frames. An example of `max > steady` is §3.3's CRNN `pool` FIFO: `frames` alternates between 0 and 1, so steady is 0 and max is 1.

### 1.3 Lookahead and warm-up

By the closed form of §1.2, after `T` input frames the network output has emitted `⌊(T − 1 − b)/S⌋ + 1` frames (`b` of the output node) — so the first `b` input frames produce **nothing**, and after that every `S` input frames produce one. For example the CRNN has `b = 6`, and its first 4-frame call emits 0 frames.

This start-up phase is the **warm-up**: every FIFO grows from its `init` size to its `steady` size. Some states are periodically larger than their steady size, during warm-up or in steady state (`max > steady`): the CRNN's `s3_pool_fifo` (`k = 2, s = 2`) holds 1 frame when `T ≡ 1, 2 (mod 4)` and 0 frames when `T ≡ 3, 0 (mod 4)` (§3.3). Fed with hop 4, every call ends at `T = 4m`, where it is 0, so `steady = 0` and `max = 1`.

`b` is a property of the graph, not of the task: the *actual* latency also depends on which instant each output frame was trained to describe. Shifting the training labels by `d` frames gives a latency of `b − d`; with `d = b` the model is causal. [Chapter 19](ch19_lookahead_vs_latency_label_shift.md) derives this in full.

### 1.4 `flush()`: injecting the right padding layer by layer

At the end of the stream, the last `b` output frames are still missing: the offline model computes them by reading the **right padding** at the end of the sequence. So `streamize` also builds a second graph, `flush_gm`, called once at the end (usually with an empty chunk). It differs from `forward_gm` as follows:

* Every window appends **its own** `pr` padding frames to its FIFO, counts with `k_eff` instead of `k_fwd` (no new frames will come, so everything that can be determined is emitted), and never consumes more than the FIFO holds.
* A transposed conv releases the frames still in its tail (plus the `op` output-padding frames), but the last `D` positions that offline does not keep — including the frames held back by `hold` — are dropped (chapter 5).
* The `c` frames a crop tail holds back are exactly the last `c` frames offline crops away, so they are dropped.

This is **not** the same as appending `lookahead` zero frames to the network input and calling `forward` once more. Offline, every layer's padding is 0; but feed zeros into the network and, after `conv1 + bias + ReLU`, the second layer sees values like `relu(bias)`, which are not 0 padding. So every layer must pad *its own* buffer (`tests/test_window.py:30-38` sets every bias to 1 precisely to catch this mistake). §3.2 measures the error. The code that builds the flush graph is in chapter 12 §1.6.

### 1.5 Independence from the chunking

How many frames each node emits, and which ones, depends only on "how many frames it has seen in total", not on how they were batched. So `torch.cat(outs + [flush])` is the same tensor for every chunking — zero-length chunks included. Only the *distribution* of frames over the calls changes (the frames emitted by a call are the difference of `N(T)`). The tests check this with random chunkings: `tests/conftest.py:42-49` draws random chunk sequences that include zero-length chunks; `tests/test_rnn.py:35-56` feeds a GRU four empty chunks in a row and checks its hidden state is untouched.

### 1.6 The steady-state theorem

**What it claims.** Let $H$ = `min_hop` and feed $H$ input frames per call, so the $m$-th call ends at $T = mH$. The theorem says that after warm-up,

1. every node $n$ emits a fixed $H/S_n$ frames per call;
2. every state holds a fixed number of frames between calls;

so every tensor in a call has the same shape on every call.

**The key: $N_n(mH)$ is linear in $m$.** After warm-up, every node has an integer $c_n$ with

$$N_n(mH) = \frac{H}{S_n}\, m + c_n$$

The slope $H/S_n$ is an integer: write $S_n$ in lowest terms as $\mathrm{num}/\mathrm{den}$; then $H/S_n = H \cdot \mathrm{den}/\mathrm{num}$, and the definition of `min_hop` guarantees $\mathrm{num} \mid H$ (chapter 5 §1.6). Going through the nodes in topological order and applying §1.2's table rule by rule shows that every node has this form:

* **Network input**: $N = T = mH$, slope $H$ ($S = 1$).
* **pointwise / layout / RNN**: $N = N_{\mathrm{in}}$, copied from the input.
* **window** $(k, s, \mathrm{pl})$: let the input be $N_{\mathrm{in}} = \alpha m + \beta$ with $\alpha = H/S_{\mathrm{in}}$. The output has $S = s \cdot S_{\mathrm{in}}$, so $\alpha/s = H/S$ is an integer too. An integer multiple of $m$ comes straight out of the floor:

  $$N = \left\lfloor \frac{\mathrm{pl} + \alpha m + \beta - k_{\mathrm{fwd}}}{s} \right\rfloor + 1 = \frac{\alpha}{s}\, m + \left\lfloor \frac{\mathrm{pl} + \beta - k_{\mathrm{fwd}}}{s} \right\rfloor + 1$$

  This is exactly where $H$ is needed: if $\alpha/s$ were not an integer, the fractional part the floor throws away would change with $m$, and $N$ would grow by uneven amounts from call to call.
* **upsample** $f$: $N = f \cdot N_{\mathrm{in}}$, slope $f\alpha$. **transposed conv**: $N = s \cdot N_{\mathrm{in}} - p - h$, slope $s\alpha$. **crop**: $N = N_{\mathrm{in}} - c$, slope unchanged.
* **sync**: $N = \min_i N_i$. The branches have the same $S$ (chapter 4 Eq. 11), hence the same slope; the min of lines with the same slope is the one with the smallest intercept, still linear.

**What warm-up is.** The derivation above ignores the table's $\max(0, \cdot)$ and $\min(\cdot, h)$. They take effect while $T$ is small: a node has not emitted anything yet, a `drop` has not finished dropping, a `hold` is not yet full. Warm-up is exactly that period; once $T$ is large enough none of these $\max$ / $\min$ take effect any more, and the linear forms above hold.

**State sizes are constant.** Every state's frame count is built from these counts, and substituting them makes the slopes cancel. For a window's FIFO, with $N = \frac{\alpha}{s} m + \gamma$:

$$\mathrm{pl} + N_{\mathrm{in}} - s N = \mathrm{pl} + (\alpha m + \beta) - s\left(\frac{\alpha}{s} m + \gamma\right) = \mathrm{pl} + \beta - s\gamma$$

independent of $m$. The other states behave the same way: `sync` $= N_i - N$ is the difference of two lines with the same slope; a transposed conv's `tail` is always $\tau$ frames, its `drop` $= \max(0, p - N_1)$ ends up at 0, and its `hold` $= \min(N_2, h)$ ends up at $h$; crops likewise; an RNN's `h` / `c` are fixed-size anyway.

**Per-call shapes are constant.** On call $m + 1$, node $n$ emits

$$N_n\big((m + 1)H\big) - N_n(mH) = \frac{H}{S_n}$$

frames, independent of $m$; the state sizes do not change either, so intermediate tensors such as `cat(state, x)` have fixed lengths too. This $H/S_n$ is the report's `in/call` / `out/call` column (chapter 5 exercise E3). §3.3 checks it on the CRNN: $H = 4$, and at $T = 4m$ the $N$ of `c1`, `c2`, `pool` are $2m - 1$, $2m - 2$, $m - 1$, slopes $2, 2, 1 = 4/S$ ($S = 2, 2, 4$), with every state size constant.

**A hop that is not a multiple of $H$.** Feeding hop frames per call, the $m$-th call ends at $T = m \cdot \mathrm{hop}$. Let $L = \operatorname{lcm}(\mathrm{hop}, H)$. Every $L/\mathrm{hop}$ calls, $T$ advances by $L$; $L$ is a multiple of $H$, so every $N_n$ grows by exactly the integer $L/S_n$ and the states return to the same sizes. So the sizes vary **periodically** with a period of $L/\mathrm{hop}$ calls (the actual period may be shorter). But within a period the number of frames emitted per call cannot be constant: the average is $\mathrm{hop}/S_n$ frames per call, and when that is not an integer it has to alternate. For example, the CRNN with $\mathrm{hop} = 3$: `pool` has $S = 4$, averaging $3/4$ frame per call, so it can only alternate between 0 and 1 (§3.3). The result is still exact, only the shapes change, which is why `analysis.py:411-411` merely warns. `tests/test_window.py:85-97` asserts that with a hop that is a multiple of $H$, shapes are constant after warm-up.

### 1.7 Keeping vs working buffer

* **keeping buffer** — the bytes that must be kept *between* calls: the sizes of all states added up (`analysis.py:73-79`), reported both in steady state and as the maximum during warm-up. This is the memory an embedded deployment must keep resident.
* **working buffer** — the peak bytes of tensor storage alive at the same time *during* one steady-state call. It is measured by actually running `forward_gm` once (`report.py:37-75`, chapter 14): a few calls first bring the states into steady state, then an `fx.Interpreter` subclass records the storage each node's output occupies; views share storage and are not counted twice. The report also names the node where the peak occurs (`c2__stream` for the CRNN).

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `N(T)` per kind | `streamization/analysis.py:189-271` `_pass_counts` | one array per node |
| placeholder / pointwise | `analysis.py:198-200, 209-210` | `T`, `N_in` |
| window counts and FIFO size | `analysis.py:217-222` | `k_fwd`, `pl + N_in − s·N` |
| `k_fwd` | `streamization/temporal.py:49-52` | `max(k_eff, s)` |
| padding value | `streamization/temporal.py:38`, `registry/handlers/window.py:127, 152` | `NEG_INF if kind == "max" else 0.0` |
| convT / upsample / crop / rnn | `analysis.py:223-268` | `tail`, `drop`, `hold`, `h`/`c` |
| init / steady / max | `analysis.py:181-186` `_mk_state`, `temporal.py:74-77` | `frames[T_steady]`, `frames.max()` |
| bytes | `temporal.py:78-92` | frames × elements per frame × dtype size |
| initial state | `streamization/temporal.py:173-187` `init_state` | `torch.full(shape, init_value)` |
| `T_max`, `T_steady` | `analysis.py:386-389` | chapter 11 |
| hop warning | `analysis.py:411-411` | non-multiple → periodic |
| forward vs flush window | `streamization/builder.py:281-302` `emit_window` | chapter 12 §1.6 |
| keeping bytes | `analysis.py:73-79` | steady / max |
| working bytes | `streamization/report.py:37-75` `measure_working_buffer` | warm up first, then measure one call |
| tests | `tests/test_analysis.py:33-46`, `tests/test_window.py:30-38, 53-56, 85-97`, `tests/test_rnn.py:35-56`, `tests/conftest.py:42-49` | |
| zoo | `model_zoo/pool.py:43-52` `maxpool_dilated_negative_input` | all-negative input, `−inf` padding |

**Window counts and FIFO size.** These lines are inside `_pass_counts(node, info, infos, T, T_steady, states)`, which `analyze()` calls once per node in topological order, one node at a time:

* `info`: the `NodeInfo` of **the current node**. A `NodeInfo` is the record the analysis keeps for every node (`temporal.py`, chapter 7 §2.4); the fields used here are `spec` (the node's `TemporalSpec`, holding `k_fwd`, `s`, `pl`, `pad_value`), `shape` / `dtype` (the tensor's shape and type from running the example input), and `counts` (the node's `N(T)`, which this code computes and fills in).
* `src`: the `NodeInfo` of **this node's input**. `_time_inputs(node, infos)` lists all of a node's time-bearing inputs as `(NodeInfo, time dim)` pairs; a window has exactly one input, and `src, src_t = ins[0]` is it (`analysis.py:201-205`). `N_in = src.counts` is the input's already-computed `N(T)` array.
* `src_t`: which dimension of `src`'s tensor is the time axis, e.g. 2 for a `(B, C, T)` layout.
* `states`: the state list shared by the whole graph; every node appends its own states to it.

For example, take the second layer of §3.1's toy model, `_2 = Conv1d(4, 1, k=3, p=1)`: `info` is `_2`'s record (output shape `(1, 1, 12)`); `src` is its input's record, the ReLU `_1` (shape `(1, 4, 12)`, `counts = [0, 0, 1, 2, 3, …]`); `src_t = 2`.

`N_in` is an array (one entry per `T`), so each line below handles every `T` at once:

```python
# streamization/analysis.py:217-222
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

Three things happen, matching the window row of §1.2's table:

1. `N = …`, `info.counts = N`: the node's `N(T)`, stored in `info`; downstream nodes read it as their `N_in`.
2. `frames = …`: how many frames the FIFO holds at every `T`, i.e. `frames(T) = pl + N_in − s·N`.
3. `states.append(_mk_state(…))`: registers the FIFO. `_mk_state` produces a `StateSpec`, **a description, not a tensor**: a name (made by `sname`, e.g. `s0_c1_fifo`), the role `fifo`, a symbolic shape (the time dim replaced by `'T'`, the batch dim by `'B'`) and dtype, the initial content (`pl` frames of `pad_value`), and the three sizes read off `frames` (below). The FIFO holds *input* frames, so the shape, dtype and elements per frame (`_frame_numel`) come from `src`, not from this node's output: in the example above, `_2`'s FIFO `s1__2_fifo` is `('B', 4, 'T')` with 4 elements per frame (the 4 channels of its input `_1`), not the output's 1.

The actual tensor is only created at run time: `init_state()` builds each initial state from its `StateSpec` with `torch.full`, `init_frames` frames of `init_value` (`temporal.py:173-187`), and the streaming graph updates it on every call.

**The three sizes of every state.** `_mk_state` does not count frames itself: it takes the `frames` array and `init_frames` computed by the caller, reads the three sizes off them in the last two lines of the `return`, and stores every other argument in the `StateSpec` as is:

```python
# streamization/analysis.py:181-186
def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

The three sizes are three arguments of the `return`. For the window call above (`_mk_state(…, frames, spec.pl, spec.pad_value, T_steady, …)`):

| `StateSpec` field | how `_mk_state` computes it | what window's fifo passes in | result |
|---|---|---|---|
| `init_frames` | `int(init_frames)`, the argument as is | `init_frames = spec.pl` | `pl` |
| `steady_frames` | `int(frames[T_steady])`, the array's entry at `T_steady` | `frames = pl + N_in − s·N` (the whole array), `T_steady` | `pl + N_in(T_max) − s·N(T_max)` |
| `max_frames` | `int(frames.max())`, the array's maximum | the same `frames` | the largest `pl + N_in(T) − s·N(T)` over all `T` |

Only `init_frames` is given directly by the caller (`pl` padding frames for a window); the other two are both read off the same `frames` array, one at `T_steady` and one as its maximum. For §1.2's `_0 = Conv1d(k=3, s=1, pl=1)`: passing `init_frames = 1` and `frames = [1, 2, 2, 2, …]` gives init 1, steady 2, max 2.

`T_steady` is simply `T_max` (`analysis.py:388`).

**`T_max` is not guaranteed to be in steady state.** `T_max` is a heuristic: `max(4·hop, 2·⌈span⌉ + 2·hop, 64)`, rounded up to a multiple of hop, where `span` is the largest `b − a` over all nodes (`analysis.py:383-387`). It assumes warm-up does not last longer than that. This holds for most models: with `a ≤ 0`, `span ≥ b`, and warm-up is usually governed by the lookahead `b`. But two ops shift `a` and `b` right together, so `span` stays small while warm-up is long:

* **A head crop** `x[..., c:]`: `conv(x)[..., 100:]` has `span = 2` and `T_max = 64`, but its `drop` state finishes dropping only at `T = 101`. The report therefore says steady is 37 frames (really 0) and the steady keeping buffer is 53 bytes (really 16).
* **A transposed conv with padding larger than `k − 1`** (PyTorch accepts it): `ConvTranspose1d(k=3, s=1, p=100)` has `T_max = 64`, but its `hold` state starts filling only after `T = 100` and is full with 98 frames at `T = 199`. The report says `hold` steady 0 and max 0 (`max_frames` only looks at `T ≤ T_max`) and a steady keeping buffer of 52 bytes, while the real value is 800: it **under-reports** the resident memory.

Only the analysis' reported `steady_frames`, `max_frames` and keeping bytes are affected. The streaming graph computes every length at run time with `size` / `min` and does not use `T_max`, so the output is still exact and the states' actual sizes are right. Forcing a longer simulation (e.g. `hop = 64`, giving `T_max = 256`) makes both examples report the right numbers.

**Forward vs flush.** What a window does on every call in the streaming graph (chapter 12 §1.6 maps it onto the code):

```
buf   = cat(FIFO, new frames)
buf   = buf followed by pr padding frames      ← flush only
L     = len(buf)
n_out = max(0, (L − k) // s + 1)               ← forward uses k_fwd, flush k_eff
output = the first n_out frames of the computed result
consumed = n_out · s                           ← in flush, also clamped to at most L
new FIFO = buf without its first consumed frames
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

By hand for `_0` (`k=3, s=1, pl=1`): `N = max(0, (1 + T − 3) // 1 + 1) = max(0, T − 1)`; FIFO `= 1 + T − N = 2` (`T ≥ 1`; init is the 1 frame of zero padding). `_2` sees `N_in = T − 1` and emits `T − 2`: the output lags by `b = 2` frames, exactly the closed form `⌊(T − 1 − 2)/1⌋ + 1 = T − 2`.

Now feed 3 frames at a time through a runner. `r.runner()` builds a small object that keeps the states; `feed(chunk)` calls `forward_gm` once and updates `run.states`; `flush()` calls `flush_gm` and then resets the states to their initial values, ready for the next sequence:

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

`1 + 3 + 3 + 3 + 2 = 12` frames. The FIFOs reach their steady 2 frames after the first call and never change again (`min_hop = 1`, so every hop is a multiple). A different chunking, with an empty chunk in the middle:

```python
run = r.runner(); outs = [run.feed(x[..., a:b]) for a, b in [(0, 1), (1, 1), (1, 6), (6, 12)]]; tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1], torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))
```

```
[0, 0, 4, 6] 2 True
```

The cumulative inputs are `T = 1, 1, 6, 12`, and `N_out(T) = T − 2` is `0, 0, 4, 10`, so the calls emit `0, 0, 4, 6` frames and `flush` the last 2: the frames per call are the differences of `N(T)`.

### 3.2 Why `flush()` cannot be replaced by zero-padding the input

Compare the maximum error against the offline result for three approaches: running the offline model on each chunk separately (chapter 1's mistake), appending 2 zero frames to the input instead of flushing, and real streaming (`runner().run(x)` = `feed` chunk by chunk, then `flush`):

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
print((naive - m(x)).abs().max().item())
run = r.runner(); ys = [run.feed(x), run.feed(torch.zeros(1, 1, 2))]
print((torch.cat(ys, -1) - m(x)).abs().max().item())
print((r.runner().run(x) - m(x)).abs().max().item())
print("pad(cat, [0, 1])" in r.forward_gm.code, "pad(cat, [0, 1])" in r.flush_gm.code)
```

```
0.20094449818134308
0.12808318436145782
2.9802322387695312e-08
False True
```

Feeding two zero frames does produce the 2 missing frames, but they are off by `0.128`: the second conv should see 0 padding, yet it sees `relu(conv1(0) + bias)`. Real streaming is off only by floating-point rounding. The last line confirms that only the flush graph appends the layer's own right padding after the first layer's `cat` (`pad(cat, [0, 1])`).

A max-pool's FIFO starts with `−inf`:

```python
mp = nn.Sequential(nn.MaxPool1d(3, stride=2, padding=1)).eval()
rp = streamize(mp, -torch.rand(1, 2, 31) - 3.0)
print(rp.init_state()[0].tolist(), rp.state_specs[0].init_value)
```

```
[[[-inf], [-inf]]] -inf
```

(`tests/test_window.py:53-56` and `model_zoo/pool.py:43-52` stream all-negative inputs, so that zero padding would certainly fail.)

### 3.3 The CRNN: warm-up, steady state, keeping bytes

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
c = CRNN().eval(); xc = torch.randn(1, 1, 256); rc = streamize(fx.symbolic_trace(c), xc)
ac = rc.analysis.analysis; print(ac.T_max, ac.hop)
for n in ("x", "c1", "relu", "c2", "add", "pool", "gru"):
    print(f"N(T) {n:5s}", ac.infos[n].counts[:13].tolist())
print("pool FIFO", (ac.infos["add"].counts - 2 * ac.infos["pool"].counts)[:13].tolist())
```

```
64 4
N(T) x     [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
N(T) c1    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) relu  [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
N(T) c2    [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) add   [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
N(T) pool  [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
N(T) gru   [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2]
pool FIFO [0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]
```

Layer by layer:

* `c1` (`k=5, s=2, pl=2`): `N = (2 + T − 5)//2 + 1 = (T − 3)//2 + 1`, first frame at `T = 3` (`b = 2`: frame 0 needs input up to 2).
* `c2` (`k=3, pl=1`, input `N_c1`): `N = N_c1 − 1`, first frame at `T = 5` (`b = 4`). `add` follows the slower `c2` (chapter 4).
* `pool` (`k=2, s=2, pl=0`, input `N_add`): `N = N_add // 2`, first frame at `T = 7` (`b = 6`). Its FIFO is `N_add − 2·N_pool`, i.e. `N_add` modulo 2: the `0, 1, 1, 0, 0, 1, 1, …` of the last line.

At `T = 4m` the three are `2m − 1`, `2m − 2`, `m − 1` — linear in `m` with slopes `2, 2, 1 = 4/S` (§1.6). The state sizes at `T = 4m`: `c1` fifo `2 + 4m − 2(2m − 1) = 4`; `c2` fifo `1 + (2m − 1) − (2m − 2) = 2`; sync `(2m − 1) − (2m − 2) = 1`; `pool` fifo `(2m − 2) − 2(m − 1) = 0` (but 1 at other `T`, hence `max = 1`). Bytes: `4·1·4 + 2·8·4 + 1·8·4 + 0 + 16·4 = 16 + 64 + 32 + 0 + 64 = 176` steady, plus the pool's extra frame at other instants (`8·4 = 32`) gives `208` max — `report.txt:16`'s `keeping buffer = 176 bytes (steady), 208 bytes (max during warm-up)`. With a runner:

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

The initial states are the layers' padding (2 frames for `c1`, 1 for `c2`), the empty sync and pool FIFOs, and the GRU's `(1, B, 16)` hidden state; after one call every FIFO has its steady size and keeps it.

With `hop = 3` (not a multiple of 4), `streamize` warns, and the per-call (output frames, `c1` fifo, sync, pool fifo) repeat with a period of `lcm(3, 4)/3 = 4` calls:

```python
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    r3 = streamize(fx.symbolic_trace(c), xc, hop=3)
print([str(m.message) for m in w if "hop" in str(m.message)])
run = r3.runner(); out = []
for k in range(9):
    y = run.feed(xc[..., 3*k:3*k+3]); st = run.states
    out.append((y.shape[1], st[0].shape[-1], st[2].shape[-1], st[3].shape[-1]))
print(" ".join(f"({p},{q},{u},{v})" for p, q, u, v in out))
```

```
['hop=3 is not a multiple of the minimal hop 4: per-call shapes will not be constant']
(0,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0) (0,4,1,1) (1,3,1,1) (1,4,1,0) (1,3,1,0)
```

Still exact; the shapes just repeat every 4 calls (12 frames).

## 4. Exercises

**E1.** For the CRNN, compute `N_pool(T)` for `T = 0..12` directly from the closed form `max(0, ⌊(T − 1 − b)/S⌋ + 1)` (`pool` has `S = 4, b = 6`) and compare with the simulation in §3.3.

<details><summary>Answer</summary>

`⌊(T − 7)/4⌋ + 1`: `T ≤ 6 → 0`; `T = 7..10 → 1`; `T = 11, 12 → 2`. Identical to the simulation `[0,0,0,0,0,0,0,1,1,1,1,2,2]`. The closed form holds for a chain of windows; merges, transposed convs and crops need `_pass_counts`, because `N(T)` then contains a `min` or `hold` / `drop` terms.
</details>

**E2.** Predict the output frames per call when the CRNN is fed 8-frame chunks (a multiple of 4), then with 6-frame chunks. Check with `rc.runner()`.

<details><summary>Answer</summary>

8 frames: `N_out(8m) = ⌊(8m − 7)/4⌋ + 1 = 2m − 1` → `1, 2, 2, 2, …` per call (1 the first time, 2 afterwards). 6 frames: `N_out(6m) = ⌊(6m − 7)/4⌋ + 1 = 0, 2, 3, 5, 6, 8, …` → `0, 2, 1, 2, 1, 2, …` per call, with a period of 2 calls (`lcm(6, 4)/6 = 2`). The runner prints exactly `[1, 2, 2, 2, 2, 2]` and `[0, 2, 1, 2, 1, 2]`.
</details>

**E3.** `k_fwd = max(k_eff, s)` (`temporal.py:49-52`). Take `Conv1d(k=1, s=2)` with 3 frames (frames 0, 1, 2) in the FIFO: how many frames are emitted when counting with `k_eff = 1`, and with `k_fwd = 2`? Why is the former wrong?

<details><summary>Answer</summary>

With `k_eff = 1`: `(3 − 1)//2 + 1 = 2` frames (reading frames 0 and 2), which would then consume `2·2 = 4` frames — but the FIFO holds only 3, frame 3 has not arrived yet. Consuming a frame that has not arrived means that frame 3, when the next call delivers it, is treated as the start of a new block, and every later frame is off by one. With `k_fwd = 2`: `(3 − 2)//2 + 1 = 1` frame (reading frame 0), consuming 2, leaving frame 2 in the FIFO; when frame 3 arrives, `(2 − 2)//2 + 1 = 1` reads frame 2 and everything stays aligned. Only in `flush` (no new frames will come) is the real `k_eff` used, with the consumption clamped to the FIFO length (chapter 12 exercise E2; the `k < s` configuration at `tests/test_window.py:15`).
</details>

**E4.** Why is the working buffer measured *after* warm-up (`report.py:48-55`) rather than on the first call?

<details><summary>Answer</summary>

On the first call the FIFOs hold only padding and several nodes emit 0 frames, so fewer tensors are alive at once than in steady state, and the measurement would come out too low. `measure_working_buffer` first feeds `min(64, ⌈(⌊lookahead⌋ + 1)/hop⌉ + 2)` hop-sized chunks so that every state reaches its steady size, then traces one representative call. The keeping buffer, by contrast, reports both steady and maximum values, because some states can be *larger* during warm-up or within a period (`max_frames`, e.g. the CRNN's pool FIFO).
</details>

## Next

[Chapter 7 — Pipeline and data structures](ch07_pipeline_and_data_structures.md): Part II starts reading the source in pipeline order — `streamize()` step by step, `Kind`, `TemporalSpec`, `StateSpec`, `NodeInfo`, `StreamizeResult`.
