# Chapter 13 — The builder II: RNN, transposed conv, upsample, crops

[← Table of contents](table_of_content.md) · 中文版：[ch13_builder_rnn_convt_upsample_crop_zh.md](ch13_builder_rnn_convt_upsample_crop_zh.md) · Next: [Chapter 14 — Runner and report](ch14_runner_and_report.md)

## Goal

* Read `emit_rnn`: the `pad_to_≥1` trick, the empty-chunk gate `h' = h + (h1 − h)·(n > 0)`, and how the original `getitem` nodes pick the `(y, h)` tuple apart.
* Read `emit_convt` step by step — overlap-add into the `tail`, the `drop` counter, the `hold` buffer, the flush path — and understand *why* the bias is added last and *why* the drop state is a length-only `int8` tensor.
* Read `emit_upsample`, `emit_crop_head` / `emit_crop_tail` and `_rest_index`.
* Walk the generated code of `convt_basic`, trace the states of a big-padding transposed conv call by call, and watch a GRU's hidden state stay untouched by empty chunks.

Prerequisites: [ch05](ch05_fractional_rates_and_min_hop.md) §1.2 (why a transposed conv needs `tail / drop / hold`, and `tau`, `D`, `h`), [ch11](ch11_analysis_counts_and_states.md) (the frame counts and shape of each state) and [ch12](ch12_builder_window_and_sync.md) (the builder machinery, and recipes and `EmitCtx` in §1.7).

## 1. Concept

### 1.1 Why three emitters start with `pad_to_≥1`

`nn.GRU`, `ConvTranspose1d` and `nn.Upsample` all refuse a zero-length time axis (`Expected sequence length to be larger than 0 in RNN`, `Only zero batch or zero channel inputs are supported`, `Input and output sizes should be greater than 0`). But empty chunks are legal — the test-suite feeds them on purpose, and a valid conv in front of an RNN delivers 0 frames for the first calls (`model_zoo/rnn.py:94-107`). So `emit_rnn`, `emit_convt` and `emit_upsample` all compute `nfr = size(x, t)` and run the kernel on `x1 = pad(x, right = max(0, 1 − nfr))` — one dummy zero frame when the chunk is empty — and then make sure that dummy frame has no effect: the output is narrowed to `nfr` frames (or `nfr·s`, `nfr·f`), and any carried state is gated.

### 1.2 `emit_rnn`: the empty-chunk gate

`emit_rnn` (`builder.py:325-367`):

```
nfr  = size(x, t)
x1   = pad_to_≥1(x)
out  = rnn(x1, h_in)               # h_in is the h state (GRU/RNN) or the (h, c) tuple (LSTM)
y, h1 = out[0], out[1]
gate = nfr > 0
y_out = narrow(y, t, 0, nfr)
h'   = h_in + (h1 − h_in) · gate   # select(new, old)
env[n] = (y_out, h')
```

The RNN is the **only one of these four emitters with no recipe** (ch09 §2.11), and
the reason is written above: `h_in` has to be assembled from state, `h'` written back to it,
and `env[n]` holds a tuple rather than a single node. A recipe's contract is "prepared input
→ one output node", which none of that fits, so `emit_rnn` stays in the builder.

With an empty chunk the GRU runs on one zero frame and produces some `h1 ≠ h_in`; the gate is `False`, so `(h1 − h_in)·False = 0` and the state is returned unchanged. `tests/test_rnn.py:35-56` checks exactly this: four 1-frame calls into a `k = 5` valid conv deliver nothing to the GRU and the hidden state stays all-zero (`wrappers.py:43`). Writing the selection as arithmetic rather than `torch.where` keeps it a plain elementwise op with a Python bool, so it traces and runs on any device without a mask tensor.

`env[n]` is a **tuple** `(y_out, h')`. The original graph reads the RNN through `getitem` nodes (`y, _ = self.gru(...)`); `_emit` resolves a `getitem` on a tuple-valued `env` entry at build time (`builder.py:164-166`) instead of emitting a node, so those original `getitem`s vanish from the streaming graph. For an LSTM `h_in` is the pair of state placeholders, `h1` is unpacked with two builder-emitted `getitem`s, and `select` is applied to each (`builder.py:358-363`).

### 1.3 `emit_convt`: overlap-add with tail, drop and hold

This section builds the overlap-add form; ch05 §1.2 ("Two ways to compute it") explains the sub-pixel alternative, which quantized transposed convs are streamed in by default and which needs no emitter of its own — it is an ordinary conv, an interleave (an UPSAMPLE, §1.4) and two crops (§1.5).

`emit_convt` (`builder.py:370-423`) is the picture of ch11 §1.4 as a graph. With `n = nfr`, `tau, D, h` from `_convt_consts`:

```
x1   = pad_to_≥1(x)
full = convT_nobias(x1)                            # StreamConvT / FnConvT: bias None, time padding & output_padding zeroed
Lf   = max(0, (n − 1)·s + k_eff)                   # real length of the contribution of n frames
full = narrow(full, 0, Lf) · (n > 0)               # dummy frame contributes nothing
ext  = pad(tail, right = n·s)                      # tau + n·s frames: old tail, then zeros
acc  = cat(ext[:Lf] + full, ext[Lf:])              # overlap-add
forward: emit e1 = acc[:n·s],  tail' = acc[n·s : n·s + tau]
flush:   emit e1 = pad(acc, right = op) — everything, plus the output padding; tail' = empty
drop : d = min(len(drop), len(e1)); e2 = e1[d:]; drop' = drop[:len(drop) − d]
hold : buf = cat(hold, e2); keep = h (forward) or D (flush)
       y = buf[: max(0, len(buf) − keep)]; hold' = the rest
out  = AddBias(y)                                 # bias added once, here
```

Two design decisions deserve a *why*:

The line `full = convT_nobias(x1)` is where the CONVT recipe runs (`convt_module` or
`convt_fn`, ch09 §2.11). It differs from a WINDOW recipe in one way: it **returns more than a
node** — a `ConvtOut` holding the computed `full`, the module that adds the bias, and that
module's arguments. The next point is why they are separated.

* **Bias after overlap-add.** `ConvTranspose` adds its bias once per output frame. Inside the overlap region two contributions are summed; if each carried the bias, overlapped frames would get it twice. Frames also sit in the `tail` across calls, so a bias would have to be subtracted and re-added. Hence `StreamConvT` (`wrappers.py:79-91`) calls `F.conv_transpose*d` with `bias=None`, the tail is bias-free, and `AddBias` (`wrappers.py:108-120`) adds `b.view(1, C, 1, …)` exactly once to the frames that are emitted. `tests/test_convtranspose.py:26-33` sets every bias to 3.0 to catch a double add.
* **Drop as a length-only `int8` tensor.** The graph is functional: every piece of state must be a tensor that goes out and comes back. The only information "frames still to drop" needs is an integer, so it is stored as the *length* of a tensor of shape `(T,)` and dtype `int8` — `size(drop, 0)` reads it, `narrow(drop, 0, 0, L − d)` decrements it, and it costs one byte per remaining frame (zero at steady state, ch11 §3.2). `emit_crop_head` uses the same device.

### 1.4 `emit_upsample`

`emit_upsample` (`builder.py:426-435`): `x1 = pad_to_≥1(x)`, hand it to the UPSAMPLE recipe — `upsample_module` reuses the original `nn.Upsample` module as it is, `interpolate_fn` substitutes `x1` into the original functional call (ch09 §2.11) —, then `narrow(y, t_out, 0, nfr·f)` along the output's time axis. Nearest upsampling by an integer factor is pointwise in "input frame" units, so there is no state — only the fractional `S = S_in / f` of ch05. A third recipe, `interleave`, serves the reshape that merges time with the dims inside it (ch09 §2.4, the sub-pixel form of a transposed conv): it re-emits the reshape with the time entry set to `len(x1) · f`. Its output time axis can sit at another position than the input's, which is why the narrow uses `t_out`.

### 1.5 `emit_crop_head` / `emit_crop_tail`

* `emit_crop_head` (`builder.py:438-449`): a `drop` counter exactly as in convT — `d = min(len(drop), len(x))`, emit `x[d:]`, shrink the counter.
* `emit_crop_tail` (`builder.py:457-468`): a `hold` buffer — `buf = cat(hold, x)`, emit `buf[: max(0, len − crop)]`, keep the last `crop` frames. Nothing is ever released in the forward graph; the flush graph is identical, so the last `crop` frames stay in the residual state — they are precisely the frames `x[..., :-c]` discards.
* `_rest_index` (`builder.py:451-455`): the registry stores the non-time part of a `getitem` (e.g. `y[:, :1, 1:]`) in `spec.extra["rest_index"]` (`registry/handlers/shape.py:79`); after the time-axis narrow the builder re-applies it with one `operator.getitem` node.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| RNN emitter | `streamization/builder.py:325-367` `emit_rnn` | `gate` at `builder.py:350`, `select` at `builder.py:352-355`, tuple `env` at `builder.py:363, 367` |
| tuple `getitem` resolution | `wrappers.py:31-32` | inside `_emit` |
| convT emitter | `builder.py:370-423` `emit_convt` | `Lf` at `builder.py:381`, overlap-add `builder.py:386-389`, forward/flush `builder.py:390-395`, drop `builder.py:397-403`, hold `builder.py:407-421`, bias `builder.py:422-423` |
| bias-free wrappers | `wrappers.py:79-106` `StreamConvT`, `FnConvT` | `zero_time` on padding and output_padding |
| bias module | `wrappers.py:108-120` `AddBias` | `b.view(shape)` with `-1` on the channel dim |
| constants | `streamization/analysis.py:101-105` `_convt_consts` | `tau, D, h` |
| upsample emitter | `builder.py:426-435` `emit_upsample` | `narrow(…, nfr·f)` |
| crop emitters | `builder.py:438-468` | `emit_crop_head`, `_rest_index`, `emit_crop_tail` |
| empty-chunk test | `tests/test_rnn.py:35-56` | hidden untouched |
| convT state test | `tests/test_convtranspose.py:36-41` | `tau = 2, D = 3, h = 1` |

`emit_rnn` in full:

```python
# streamization/builder.py:325-367
def emit_rnn(self, n: Node, info: NodeInfo):
    spec = info.spec
    t = spec.time_dim
    src = self._time_src(n, t)
    x = self.lookup(src)
    rank = len(self.infos[src.name].shape)
    fn = spec.recipe_args.get("fn")          # an ATen RNN op (torch.export) instead of a module
    nfr = self.size(x, t)
    x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
    lstm = spec.recipe_args["lstm"]
    if lstm:
        h_in = tuple(self.state_in[st.name] for st in info.states)
    else:
        h_in = self.state_in[info.states[0].name]
    if fn is None:
        self.root[n.target] = self.gm.get_submodule(n.target)
        out = self.g.call_module(n.target, (x1, h_in))
    else:
        rest = map_arg(n.args[2:], self.lookup)
        out = self.g.call_function(fn, (x1, list(h_in) if lstm else h_in, *rest))
    y = self.g.call_function(operator.getitem, (out, 0))
    if fn is not None and lstm:              # flat (out, h, c)
        h1 = tuple(self.g.call_function(operator.getitem, (out, i)) for i in (1, 2))
    else:
        h1 = self.g.call_function(operator.getitem, (out, 1))
    gate = self.gt0(nfr)

    def select(new, old):
        # old + (new - old) * (n > 0)
        d = self.g.call_function(operator.sub, (new, old))
        return self.g.call_function(operator.add, (old, self.g.call_function(operator.mul, (d, gate))))

    y_out = self.narrow(y, t, 0, nfr)
    if lstm:
        hs = h1 if isinstance(h1, tuple) else tuple(self.g.call_function(operator.getitem, (h1, i)) for i in range(2))
        new_h = tuple(select(hs[i], h_in[i]) for i in range(2))
        for st, v in zip(info.states, new_h):
            self.state_out[st.name] = v
        self.env[n] = (y_out, *new_h) if fn is not None else (y_out, new_h)
    else:
        new_h = select(h1, h_in)
        self.state_out[info.states[0].name] = new_h
        self.env[n] = (y_out, new_h)
```

* Line 290: `fn` is set when the node is an ATen RNN op (`aten.lstm.input` and friends from `torch.export`, or the `streamization::` ops with the same schema that `export_for_streaming` writes; see `docs/pt2e.md`) rather than a `call_module`.
* Lines 332-333: `nfr` and `pad_to_≥1` (§1.1).
* Lines 335-344: the state is passed as the RNN's second argument — one placeholder for a GRU, a tuple of the two `(h, c)` placeholders for an LSTM. A module goes into the new `root` under its original target (line 340, like the ordinary modules of ch12 §1.5, so the parameters are shared) and is called with `call_module`; an ATen op is re-emitted with its remaining arguments (the weight list and the flags) looked up (lines 343-344), and takes the LSTM state as a list.
* Lines 345-349: `getitem`s split the output. A module returns `(y, h1)` with `h1 = (h, c)` for an LSTM; the ATen LSTM returns the flat `(y, h, c)`, so `h1` is already a pair of nodes.
* Lines 350-355: the gate and `select` (§1.2). `gt0` is ch12 §1.4's integer helper; it emits the `size > 0` node.
* Lines 357-367: the output is narrowed to `nfr` frames; the new states go into `state_out`, and `env[n]` is stored as a tuple for the original graph's `getitem`s (§1.2) — `(y, (h, c))` for a module, the flat `(y, h, c)` for the ATen LSTM, matching what each graph's `getitem`s index.

The overlap-add core and the forward / flush split:

```python
# streamization/builder.py:381-395
Lf = self.max_(0, self.add(self.mul(self.sub(nfr, 1), spec.s), spec.k_eff))
full = self.narrow(full, t, 0, Lf)
full = self.g.call_function(operator.mul, (full, self.gt0(nfr)))
ns = self.mul(nfr, spec.s)
tail = self.state_in[states["tail"].name]
ext = self.pad_time(tail, t, rank, 0, ns)                          # tau + n*s
head = self.g.call_function(operator.add, (self.narrow(ext, t, 0, Lf), full))
rest = self.narrow(ext, t, Lf, self.sub(self.add(tau, ns), Lf))
acc = self.cat([head, rest], t)
if self.final:
    e1 = self.pad_time(acc, t, rank, 0, spec.op)
    self.state_out[states["tail"].name] = self.narrow(acc, t, 0, 0)
else:
    e1 = self.narrow(acc, t, 0, ns)
    self.state_out[states["tail"].name] = self.narrow(acc, t, ns, tau)
```

The drop counter:

```python
# streamization/builder.py:397-403
if "drop" in states:
    drop = self.state_in[states["drop"].name]
    Ld = self.size(drop, 0)
    Le = self.size(e1, t)
    d = self.min_(Ld, Le)
    e2 = self.narrow(e1, t, d, self.sub(Le, d))
    self.state_out[states["drop"].name] = self.narrow(drop, 0, 0, self.sub(Ld, d))
```

## 3. Worked example

### 3.1 `convt_basic`: the generated forward

`model_zoo/upsample.py:9-11`: ConvTranspose1d(2, 3, k=4, s=2, p=1) → ReLU → ConvTranspose1d(3, 1, k=3, s=1, p=1). Both layers have `tau = 2, D = 1, h = 0` (`4 − 2 = 2`, `p = 1`, `1 − 2 − 0 < 0`), so each gets a `tail` and a `drop` but no `hold`:

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn
from streamization import streamize
from streamization.analysis import _convt_consts
from model_zoo import by_name, Seq
e = by_name("convt_basic"); m, x = e.build(), e.example_input(); r = streamize(m, x)
an = r.analysis.analysis
print([(n, _convt_consts(an.infos[n].spec)) for n in ("body_0", "body_2")])
print([(s.name, s.role, s.init_frames, s.steady_frames) for s in r.state_specs])
```

```
[('body_0', (2, 1, 0)), ('body_2', (2, 1, 0))]
[('s0_body_0_tail', 'tail', 2, 2), ('s1_body_0_drop', 'drop', 1, 0), ('s2_body_2_tail', 'tail', 2, 2), ('s3_body_2_drop', 'drop', 1, 0)]
```

The first layer's block of the code printed by `print(r.forward_gm.code)`, annotated (the `= None`s omitted; the second layer is the same with `s = 1`, `k = 3`; the line numbers are where in `builder.py` each line is emitted):

```python
def forward(self, x, s0_body_0_tail, s1_body_0_drop, s2_body_2_tail, s3_body_2_drop):
    size = x.size(2)                                            # nfr
    sub = 1 - size
    max_1 = max(0, sub)
    pad = torch.nn.functional.pad(x, [0, max_1])                # x1 = pad_to_≥1                     :482
    body_0__stream = self.body_0__stream(pad)                   # convT without bias / padding       :485-486
    sub_1 = size - 1
    mul = sub_1 * 2
    add = mul + 4                                               # (n − 1)·s + k_eff
    max_2 = max(0, add)                                         # Lf                                 :496
    narrow = body_0__stream.narrow(2, 0, max_2)
    gt = size > 0
    mul_1 = narrow * gt                                         # full · (n > 0)                     :498
    mul_2 = size * 2                                            # n·s
    pad_1 = torch.nn.functional.pad(s0_body_0_tail, [0, mul_2]) # ext = tail ++ zeros                :501
    narrow_1 = pad_1.narrow(2, 0, max_2)
    add_1 = narrow_1 + mul_1                                    # head: overlap-add                  :502
    add_2 = 2 + mul_2                                           # tau + n·s   (tau folded to 2)
    sub_2 = add_2 - max_2
    narrow_2 = pad_1.narrow(2, max_2, sub_2)                    # rest                               :503
    cat = torch.cat([add_1, narrow_2], 2)                       # acc                                :504
    narrow_3 = cat.narrow(2, 0, mul_2)                          # e1 = first n·s frames              :509
    narrow_4 = cat.narrow(2, mul_2, 2)                          # new tail (tau = 2 frames)          :510
    size_1 = s1_body_0_drop.size(0)                             # frames still to drop               :514
    size_2 = narrow_3.size(2)
    min_1 = min(size_1, size_2)
    sub_3 = size_2 - min_1
    narrow_5 = narrow_3.narrow(2, min_1, sub_3)                 # e2 = e1[d:]                        :517
    sub_4 = size_1 - min_1
    narrow_6 = s1_body_0_drop.narrow(0, 0, sub_4)               # drop' (shorter by d)               :518
    size_3 = narrow_5.size(2);  size_3 = None                   # Lb (unused: h = 0, no hold)        :526
    body_0__bias = self.body_0__bias(narrow_5)                  # AddBias                           :537-538
    body_1 = getattr(self.body, "1")(body_0__bias)              # ReLU: emit_copy
    ...
    return (body_2__bias, narrow_4, narrow_6, narrow_11, narrow_13)
```

Note `add_2 = 2 + mul_2`: `tau` is a Python int, so `add(tau, ns)` folded the constant and only the dynamic `ns` became a node (ch12 §1.4). Feed it frame by frame with `hop = 1`:

```python
run = r.runner()
print([run.feed(x[..., i:i + 1]).shape[-1] for i in range(6)], [tuple(s.shape) for s in run.states])
```

```
[0, 2, 2, 2, 2, 2] [(1, 3, 2), (0,), (1, 1, 2), (0,)]
```

In steady state each call emits `2` frames (`out/call = hop / S = 1 / (1/2) = 2`), but the first call emits 0 (exercise E1 explains why). The state shapes are fixed from the first frame on: the two tails hold 2 frames each, and both drop counters are already empty.

### 3.2 Big padding: tail, drop and hold call by call

`Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3))` — the model of `tests/test_convtranspose.py:36-41`, `tau = 2, D = 3, h = 1`. Feed one frame at a time and look at the states `(tail, drop, hold)`:

```python
m2 = Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3)).eval(); x2 = torch.randn(1, 2, 30)
r2 = streamize(m2, x2); run = r2.runner()
for i in range(4):
    y = run.feed(x2[..., i:i + 1])
    print(f"call {i}: out {y.shape[-1]} states {[tuple(s.shape) for s in run.states]}")
tail = run.flush(x2[..., 4:])
print("flush out", tail.shape[-1], "offline", m2(x2).shape[-1])
```

```
call 0: out 0 states [(1, 2, 2), (1,), (1, 2, 0)]
call 1: out 0 states [(1, 2, 2), (0,), (1, 2, 1)]
call 2: out 2 states [(1, 2, 2), (0,), (1, 2, 1)]
call 3: out 2 states [(1, 2, 2), (0,), (1, 2, 1)]
flush out 52 offline 56
```

Call 0: the accumulator emits `n·s = 2` frames, the drop counter (init 3) swallows both and shrinks to 1. Call 1: 2 more frames, 1 dropped, 1 goes into `hold` (`h = 1`), nothing emitted. From call 2 on: 2 in, 2 out through the hold buffer. This is `N1 = 2T, N2 = max(0, 2T − 3), N = max(0, N2 − 1)` of ch11 — `0, 0, 2, 4, …`. The flush receives the remaining 26 frames, releases the tail, appends `op = 0` zeros and cuts `D = 3` frames from the end of `cat(hold, e2)`: `4 + 52 = 56 = (30 − 1)·2 − 6 + 4` offline frames in total.

In the flush graph the two differences are visible as `narrow_3 = cat.narrow(2, 0, 0)` (empty new tail; `e1` is the whole accumulator) and `sub_5 = size_3 - 3` (`keep = D = 3` instead of `h = 1`).

### 3.3 `gru_after_valid_conv_warmup`: the hidden state ignores empty chunks

`model_zoo/rnn.py:94-107`: Conv1d(2, 3, k=5, s=2) (no padding) → permute to `(T, B, C)` → GRU. `hop = 2`, lookahead 4: with 1-frame chunks the GRU receives nothing for the first four calls.

```python
e = by_name("gru_after_valid_conv_warmup"); m, x = e.build(), e.example_input(); r = streamize(m, x)
run = r.runner()
for i in range(7):
    before = run.states[-1].norm().item(); y = run.feed(x[..., i:i + 1]); after = run.states[-1].norm().item()
    print(f"call {i}: frames out = {y.shape[0]}, |h| {before:.4f} -> {after:.4f}, changed = {before != after}")
h0 = run.states[-1].clone(); y = run.feed(x[..., 7:7])
print("empty chunk: out", y.shape[0], "h unchanged:", torch.equal(h0, run.states[-1]))
```

```
call 0: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 1: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 2: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 3: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 4: frames out = 1, |h| 0.0000 -> 0.5117, changed = True
call 5: frames out = 0, |h| 0.5117 -> 0.5117, changed = False
call 6: frames out = 1, |h| 0.5117 -> 0.5285, changed = True
empty chunk: out 0 h unchanged: True
```

The generated GRU block (`r.forward_gm.code`, trimmed) shows the gate:

```python
    size_1 = permute.size(0)
    sub_3 = 1 - size_1
    max_3 = max(0, sub_3)
    pad_1 = torch.nn.functional.pad(permute, [0, 0, 0, 0, 0, max_3])   # pad_to_≥1 on dim 0 of a rank-3 tensor
    gru = self.gru(pad_1, s1_gru_h)
    getitem = gru[0]
    getitem_1 = gru[1]
    gt = size_1 > 0                                                     # gate
    narrow_2 = getitem.narrow(0, 0, size_1)                             # y_out
    sub_4 = getitem_1 - s1_gru_h
    mul_1 = sub_4 * gt
    add_1 = s1_gru_h + mul_1                                            # h' = h + (h1 − h)·gate
    return (narrow_2, narrow_1, add_1)
```

For an LSTM that returns its state tuple (`model_zoo/rnn.py:42-52`, `y * 2, (h, c)`), the code additionally has `getitem_2 = getitem_1[0]`, `getitem_3 = getitem_1[1]` (builder-emitted, `builder.py:359`), one `select` per state, and the output line `return ((mul_2, (add, add_1)), add, add_1)` — the original `(h, c)` getitems were resolved through the `env` tuple and the gated states appear both inside the model's output and as the carried states.

## 4. Exercises

**E1.** In `convt_basic` both drop counters have `init = 1` and are empty after the first frame, and `out/call = 2` at `hop = 1`. Yet the per-call output is `[0, 2, 2, 2, …]`. Where does the first frame go?

<details><summary>Answer</summary>

Follow the counts of ch11: layer 1 (`s = 2, p = 1, h = 0`) has `N = max(0, 2T − 1)`, i.e. `[0, 1, 3, 5, …]` — after the first frame the accumulator emits `n·s = 2` frames, its drop counter removes 1, and **1** frame reaches the ReLU and layer 2. Layer 2 (`s = 1, p = 1, h = 0`) has `N = max(0, N_in − 1) = [0, 0, 2, 4, …]`: its own drop counter (init 1) swallows that single frame, so the model emits 0. From the second call on both drops are empty and each layer passes 2 frames per call. Check with the two layers' `counts` and by streaming the first layer alone:

```python
e = by_name("convt_basic"); m, x = e.build(), e.example_input(); r = streamize(m, x)
an = r.analysis.analysis
print(an.infos["body_0"].counts[:5].tolist(), an.infos["body_2"].counts[:5].tolist())
run1 = streamize(Seq(m.body[0]), x).runner()
print([run1.feed(x[..., i:i + 1]).shape[-1] for i in range(4)])
```

```
[0, 1, 3, 5, 7] [0, 0, 2, 4, 6]
[1, 2, 2, 2]
```
</details>

**E2.** Explain, using `AddBias.forward` (`wrappers.py:114-120`), what shape the bias is viewed as for a 2d transposed conv with time on the width axis, and why the same module works for both `nd = 1` and `nd = 2`.

<details><summary>Answer</summary>

`shape = [1] * y.dim()` with `shape[y.dim() − nd − 1] = -1`: for `y` of shape `(B, C, H, W)` and `nd = 2` the index is `4 − 2 − 1 = 1`, so the bias becomes `(1, C, 1, 1)`; for `nd = 1` and `(B, C, T)` it becomes `(1, C, 1)`. The channel axis is always `nd + 1` positions from the end, whichever axis is time, so the module needs only `nd`.
</details>

**E3.** For `x[..., 2:][..., :-1]` after a `Conv1d(k=3, p=2)` (the `_Crop` model of `tests/test_analysis.py:144-150`), list the states, predict the total frames emitted for a 20-frame input, and say where the last frame goes.

<details><summary>Answer</summary>

States: `s0_c_fifo` (fifo, init 2), `s1_getitem_drop` (drop, init 2, `int8`), `s2_getitem_1_hold` (hold, steady 1). The conv with `p = 2` produces `20 + 2 = 22` frames offline; the crops leave `22 − 2 − 1 = 19`. Streaming emits 19 frames in total (2 dropped once by the counter, 1 permanently kept in the hold buffer); the last frame is in the residual `hold` state returned by `flush_gm` and never output — exactly the frame `[..., :-1]` discards. We call `flush_gm` directly here (rather than `run.flush()`) to see the residual states it returns:

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import _Crop
torch.manual_seed(0)
mc = _Crop().eval(); xc = torch.randn(1, 2, 20); rc = streamize(mc, xc)
print([(s.name, s.role, s.init_frames, s.steady_frames) for s in rc.state_specs])
run = rc.runner(); outs = [run.feed(xc[..., i:i + 1]) for i in range(20)]
y, *residual = rc.flush_gm(xc[..., 20:], *run.states)
outs.append(y)
print(sum(o.shape[-1] for o in outs), mc(xc).shape[-1], torch.allclose(torch.cat(outs, -1), mc(xc), atol=1e-6), [tuple(s.shape) for s in residual])
```

```
[('s0_c_fifo', 'fifo', 2, 2), ('s1_getitem_drop', 'drop', 2, 0), ('s2_getitem_1_hold', 'hold', 0, 1)]
19 19 True [(1, 2, 2), (0,), (1, 2, 1)]
```

The last residual state, `(1, 2, 1)`, is that one frame in the hold.
</details>

**E4.** Why can the flush graph set the new `tail` to `narrow(acc, t, 0, 0)` (empty) instead of `tau` frames?

<details><summary>Answer</summary>

At flush there is no next input frame, so the last `tau` accumulator frames are already final: nothing will be added to them. `e1 = pad(acc, right = op)` releases the whole accumulator (plus the output padding), and the `keep = D` cut then removes the frames that the offline `padding=p` would have removed from the end. But the flush graph must still return a value for every state: `emit_output` returns all new states in `state_specs` order (ch12 §1.3), and the empty tail is the value in the tail's slot. `StreamRunner.flush` takes only the first element of the result and then resets the states to their initial values (`runner.py:40-45`), so these residual states are never used again.
</details>

## Next

[Chapter 14 — Runner and report](ch14_runner_and_report.md): the thin `StreamRunner` that drives `forward_gm` / `flush_gm`, `verify_equivalence`, and how the `Report` table, `to_dict()` and the measured working buffer are produced.
