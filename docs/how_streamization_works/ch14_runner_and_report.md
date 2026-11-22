# Chapter 14 — Runner and report

[← Table of contents](table_of_content.md) · 中文版：[ch14_runner_and_report_zh.md](ch14_runner_and_report_zh.md) · Next: [Chapter 15 — The model zoo and the test suite](ch15_model_zoo_and_tests.md)

## Goal

* Read `StreamRunner` (`reset / feed / flush / run`), `_empty_chunk`, `concat_outputs` and `verify_equivalence` — the thin layer that drives `forward_gm` / `flush_gm` and that every test relies on.
* Understand the `Report`: how every column of `rows()` is derived from `NodeInfo` / `StateSpec`, what `to_dict()` and `to_table()` contain, and the scalar properties `receptive_field / effective_stride / effective_padding` and their google-research vocabulary.
* Understand `measure_working_buffer`: an `fx.Interpreter` that records tensor storages and computes peak liveness.
* Recompute the CRNN keeping buffer (176 / 208 bytes) by hand and decompose the 576-byte working-buffer peak.

Prerequisites: [ch01](ch01_overview.md) (the API), [ch06](ch06_exact_fifo_semantics.md) §1.7 (what the keeping and working buffers are), [ch11](ch11_analysis_counts_and_states.md) (`StateSpec`), [ch12](ch12_builder_window_and_sync.md) (`meta["orig"]`, the output tuple).

## 1. Concept

### 1.1 The runner

The generated graphs are functional — `forward(x, *states) -> (y, *new_states)` — so `StreamRunner` (`runner.py:22-61`) only has to carry the state list:

* `reset()`: `states = result.init_state(batch_size, device, dtype)` (left-padding values, zero or constant RNN states, ch11).
* `feed(chunk)`: call `forward_gm`, keep `out[1:]` as the new states, remember the chunk as `_last`, return `out[0]`.
* `flush(last=None)`: call `flush_gm` with `last` or, if none, an **empty chunk**; then `reset()`, return the tail. `_empty_chunk` (`:12-19`) narrows `_last` to 0 frames — same shape, dtype and device as what the user has been feeding — and falls back to `zeros(input_shape with time = 0)` when nothing was fed yet.
* `run(x, hop=None, chunk_sizes=None)`: cut `x` into `hop`-sized chunks (default `result.hop`, remainder as a last shorter chunk) or into the explicit `chunk_sizes` (which must sum to the length — an `AssertionError` otherwise), feed them, flush, and `concat_outputs`.

### 1.2 `concat_outputs`: a pytree of outputs

A model may return a tuple / nested structure, e.g. `(y, (h, c))` from an LSTM. `streamize()` records `result.output_time_dims` (`__init__.py:67, 73`): the same tree with, for every leaf, its time dim or `None`. `concat_outputs` (`runner.py:133-145`) flattens the per-chunk outputs, `torch.cat`s the leaves with a time dim and takes the **last** chunk's value for leaves without one (the final hidden state is the one after the last chunk), then rebuilds the tree.

### 1.3 `verify_equivalence`

`verify_equivalence(gm, result, x, hops=(None,), rtol=1e-5, atol=1e-6, chunk_sizes=None, min_scale=None)` (`runner.py:148-177`) computes `ref = gm(x)` once, requires every floating output to peak at `min_scale` or more (default `100 · atol`; below it `allclose` cannot tell the output from zeros) and, for each hop (or the single explicit `chunk_sizes`), streams `x` with a fresh runner, flattens both results, asserts the same number of leaves, asserts **equal shapes** (so a missing or extra frame is a hard error, not a numerical one), accumulates the worst `max |a − b|`, asserts `allclose`, and returns the worst error. `assert_streams_equal` (`tests/conftest.py:12-47`) calls it in float64 with `{1, H, 2H, H+1, L//3, L}` and two random chunkings (ch15).

### 1.4 The `Report`

`Report` (`report.py:94-214`) wraps the `Analysis` of ch10–11 plus the measured `working_bytes` and `working_peak_node`. `Report.from_analysis(an, result)` (`:98-108`) is called last in `streamize()` (`__init__.py:75`): it stores itself on the result, measures the working buffer, and copies the per-node peaks into `NodeInfo.live_bytes_here`.

Scalars (`:111-146`), with the google-research / Distill vocabulary of the README (output `j` reads input `[j·S − padding, j·S − padding + rf − 1]`):

| property | value | reference name |
|---|---|---|
| `receptive_field` | `rf = b − a + 1` of the output (`inf` after an RNN) | receptive field |
| `effective_stride` | `S_out` | effective stride |
| `effective_padding` | `−a` of the output; `None` if `a = −inf` | effective padding |
| `lookahead` | `max(b, 0)` | — |
| `keeping_bytes`, `keeping_bytes_max` | sums of `StateSpec.bytes_steady / bytes_max` | — |

`rows()` (`:149-168`) builds one dict per node with `S`, from the node's `TemporalSpec` and `NodeInfo`:

| column | source |
|---|---|
| `k`, `s` | `k_eff`, `s` — only for WINDOW and CONVT |
| `pl`, `pr` | WINDOW: `pl`, `pr`; CONVT: `pl = p` (time padding), `pr = -` |
| `S, rate, a, b, rf, lookahead` | `NodeInfo` (ch10) |
| `in/call`, `out/call` | `in_frames_per_call`, `out_frames_per_call` (ch11) |
| `state_frames` | sum of `steady_frames` over the node's time states; `"fixed"` if it only has fixed-shape (RNN) states; else 0 |
| `keeping_bytes` | sum of `bytes_steady` over the node's states |
| `live_bytes` | `live_bytes_here` measured below, `-` if never live |

`to_dict()` (`:170-183`) is JSON-serialisable: the scalars, `states` (one entry per `StateSpec` with frames and bytes), `nodes` (the rows, `Fraction`s and floats rendered by `_fmt`), and `sync` (`Analysis.sync_details()`: per multi-input node the branches' `[a, b]`, centre, `delay_steady / delay_max` and the `misaligned` flag). `to_table()` (`:185-209`) is the text of `report.txt`: the aligned columns, the summary lines and the branch alignment block; `str(report)` is the same.

### 1.5 Measuring the working buffer

`measure_working_buffer(result)` (`report.py:37-75`) answers "how many bytes of tensor storage are alive at once during one steady-state forward call?":

1. Build a random chunk of `hop` frames and **warm up** a runner with `n_warmup = min(64, ceil((floor(lookahead) + 1) / hop) + 2)` feeds, so the states have their steady sizes.
2. Run one more call through `_LiveTracker(forward_gm)` (`:18-34`), an `fx.Interpreter` whose `run_node` records, for every node, the set of `(data_ptr, nbytes)` of the **untyped storages** of its tensor outputs (empty tensors skipped). Storages, not tensors: a `narrow` view adds the same `(ptr, nbytes)` as its base and is therefore never double counted.
3. Liveness: `last_use[n]` is the index of the last node that uses `n` (`:59-60`). At step `i` the live set is the union of the storages of all nodes `m ≤ i` with `last_use[m] ≥ i` (the `output` node always); the total is the sum of `nbytes` over that set. The peak over `i` and the node where it occurs are the reported `working_bytes` / `working_peak_node`; per original node (via `meta["orig"]`, ch12) the maximum total is kept in `per_orig` → `live_bytes_here` (placeholders are skipped).

Because storages are counted, a state that is a view of last call's `cat` buffer keeps that whole buffer alive: the tracker records 32 bytes for `s0_c1_fifo` although the state holds 4 frames × 4 bytes = 16.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| empty chunk | `streamization/runner.py:12-19` `_empty_chunk` | narrow `_last` to 0 frames, else zeros |
| runner | `runner.py:22-61` `StreamRunner` | `reset :30`, `feed :34`, `flush :40`, `run :47` |
| chunk-size check | `runner.py:59` | `"chunk_sizes must sum to the sequence length"` |
| output pytree | `runner.py:133-145` `concat_outputs` | `items[-1]` for non-time leaves (`:73`) |
| equivalence | `runner.py:148-177` `verify_equivalence` | shape assert `:154`, worst `:156`, allclose `:157` |
| storage tracker | `streamization/report.py:18-34` `_LiveTracker` | `untyped_storage()` at `:31` |
| working buffer | `report.py:37-75` `measure_working_buffer` | `n_warmup :50`, `last_use :60`, peak `:69`, `per_orig :74` |
| report wiring | `report.py:100-110`, `streamization/__init__.py:75` | `Report.from_analysis(an, res)` |
| scalars | `report.py:113-148` | `effective_stride`, `effective_padding`, `keeping_bytes` |
| rows / dict / table | `report.py:151-170`, `:170-183`, `:185-209` | `state_frames` at `:164` |
| tests | `tests/test_report.py:15-25`, `:28-40`, `:43-51` | keeping vs measured, peak bounds, dict |

The runner core:

```python
# streamization/runner.py:34-45
def feed(self, chunk: torch.Tensor):
    out = self.result.forward_gm(chunk, *self.states)
    self.states = list(out[1:])
    self._last = chunk
    return out[0]

def flush(self, last: Optional[torch.Tensor] = None):
    if last is None:
        last = _empty_chunk(self.result, self._last, self.batch_size, self.device, self.dtype)
    out = self.result.flush_gm(last, *self.states)
    self.reset()
    return out[0]
```

The storage recorder and the liveness loop:

```python
# streamization/report.py:25-34
def run_node(self, n):
    out = super().run_node(n)
    leaves, _ = tree_flatten(out)
    st = set()
    for l in leaves:
        if isinstance(l, torch.Tensor) and l.numel() > 0:
            s = l.untyped_storage()
            st.add((s.data_ptr(), s.nbytes()))
    self.records.append((n, st))
    return out
```

```python
# streamization/report.py:61-76
for n in nodes:
    last_use[n] = max([index[u] for u in n.users if u in index] + [index[n]])
store = dict(tracker.records)
peak, peak_node, per_orig = 0, None, {}
for i, n in enumerate(nodes):
    live = set()
    for m in nodes[: i + 1]:
        if last_use[m] >= i or m.op == "output":
            live |= store[m]
    total = sum(nb for _, nb in live)
    if total > peak:
        peak, peak_node = total, n.name
    if n.op == "placeholder":
        continue
    orig = n.meta.get("orig", n.name)
    per_orig[orig] = max(per_orig.get(orig, 0), total)
```

## 3. Worked example

### 3.1 `to_dict()` of the CRNN

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import json, torch, torch.fx as fx
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
model = CRNN().eval(); x = torch.randn(1, 1, 256); gm = fx.symbolic_trace(model)
r = streamize(gm, x); rep = r.analysis; d = rep.to_dict()
print(list(d))
print({k: d[k] for k in ("min_hop", "hop", "receptive_field", "lookahead", "S_out", "keeping_bytes_steady", "keeping_bytes_max", "working_bytes", "working_peak_node")})
for s in d["states"]: print(" ", s)
print(json.dumps(d["sync"]))
print(d["nodes"][1])
```

```
['min_hop', 'hop', 'receptive_field', 'lookahead', 'S_out', 'keeping_bytes_steady', 'keeping_bytes_max', 'working_bytes', 'working_peak_node', 'states', 'nodes', 'sync']
{'min_hop': 4, 'hop': 4, 'receptive_field': inf, 'lookahead': 6.0, 'S_out': '4', 'keeping_bytes_steady': 176, 'keeping_bytes_max': 208, 'working_bytes': 576, 'working_peak_node': 'c2__stream'}
  {'name': 's0_c1_fifo', 'owner': 'c1', 'role': 'fifo', 'shape': ('B', 1, 'T'), 'dtype': 'torch.float32', 'init_frames': 2, 'steady_frames': 4, 'max_frames': 4, 'bytes_steady': 16, 'bytes_max': 16}
  {'name': 's1_c2_fifo', 'owner': 'c2', 'role': 'fifo', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 1, 'steady_frames': 2, 'max_frames': 2, 'bytes_steady': 64, 'bytes_max': 64}
  {'name': 's2_add_sync_relu', 'owner': 'add', 'role': 'sync', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 1, 'max_frames': 1, 'bytes_steady': 32, 'bytes_max': 32}
  {'name': 's3_pool_fifo', 'owner': 'pool', 'role': 'fifo', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 0, 'max_frames': 1, 'bytes_steady': 0, 'bytes_max': 32}
  {'name': 's4_gru_h', 'owner': 'gru', 'role': 'h', 'shape': (1, 'B', 16), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 0, 'max_frames': 0, 'bytes_steady': 64, 'bytes_max': 64}
[{"node": "add", "S": "2", "misaligned": false, "centre_spread": "0", "branches": [{"input": "relu_1", "a": "-4", "b": "4", "centre": "0", "delay_steady": 0, "delay_max": 0}, {"input": "relu", "a": "-2", "b": "2", "centre": "0", "delay_steady": 1, "delay_max": 1}]}]
{'node': 'c1', 'kind': 'window', 'k': 5, 's': 2, 'pl': 2, 'pr': 2, 'S': '2', 'rate': '1/2', 'a': '-2', 'b': '2', 'rf': '5', 'lookahead': '2', 'in/call': '4', 'out/call': '2', 'state_frames': 4, 'keeping_bytes': 16, 'live_bytes': 416}
```

The `sync` entry is the `branch alignment` line of `report.txt:20` in structured form: both branches have centre 0 (`aligned`), and the `relu` branch is delayed by 1 frame — the `s2_add_sync_relu` state. The `receptive_field` scalar is `inf` (GRU) and `effective_padding` is `None` for the same reason; for the two-conv toy of ch01 they are `rf = 5, S = 1, effective_padding = 2`: output `j` reads `[j − 2, j + 2]`.

### 3.2 Keeping bytes by hand

`bytes_steady = steady_frames × frame_numel × itemsize` for time states (`frame_numel` uses the example batch `B = 1`), and the fixed-shape GRU state is `1 × B × 16` floats:

```
s0_c1_fifo        4 frames × (1·1)  × 4 B =  16
s1_c2_fifo        2 frames × (1·8)  × 4 B =  64
s2_add_sync_relu  1 frame  × (1·8)  × 4 B =  32
s3_pool_fifo      0 frames × (1·8)  × 4 B =   0
s4_gru_h          (1·1·16)          × 4 B =  64
                                     steady = 176 B
max: pool FIFO 1 frame → +32           max = 208 B
```

Measure it with a runner: feed the whole input in hops of 4, then add up the states' bytes.

```python
run = r.runner()
for k in range(0, 256, 4):
    run.feed(x[..., k:k + 4])
print([tuple(s.shape) for s in run.states], sum(s.numel() * s.element_size() for s in run.states))
```

```
[(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)] 176
```

`tests/test_report.py:15-25` does the same check on the zoo's `crnn` model: the actual state bytes must equal `keeping_bytes`.

### 3.3 The 576-byte working-buffer peak

Reproduce the steps of `measure_working_buffer` (4 warm-up feeds, the same `n_warmup` that `:50` computes) and list every storage alive at the step of the peak node `c2__stream`, together with the nodes that recorded it:

```python
from streamization.report import _LiveTracker
xs = torch.randn(1, 1, 4); run = r.runner()
for _ in range(4): run.feed(xs)
tr = _LiveTracker(r.forward_gm); tr.run(xs, *run.states)
nodes = [n for n, _ in tr.records]; index = {n: i for i, n in enumerate(nodes)}
last_use = {n: max([index[u] for u in n.users if u in index] + [index[n]]) for n in nodes}
store = dict(tr.records)
i = next(k for k, n in enumerate(nodes) if n.name == "c2__stream")
live = {}
for m in nodes[: i + 1]:
    if last_use[m] >= i or m.op == "output":
        for s in store[m]:
            live.setdefault(s, []).append(m.name)
print(sum(nb for _, nb in live), sorted((nb, names) for (_, nb), names in live.items()))
byname = {n.name: s for n, s in tr.records}
print([nb for _, nb in byname["s0_c1_fifo"]], byname["pad_1"] == byname["cat_1"], r.analysis.working_bytes, r.analysis.working_peak_node)
```

```
576 [(32, ['narrow_1']), (64, ['c2__stream']), (64, ['relu']), (64, ['s4_gru_h']), (96, ['s2_add_sync_relu']), (128, ['cat_1']), (128, ['pad_1'])]
[32] False 576 c2__stream
```

The second line confirms the claims of §1.5: the storage of the placeholder `s0_c1_fifo` is 32 bytes; `pad_1` and `cat_1` are two different storages; and the report's `working_bytes` and peak node match this one.

At `c2__stream` these seven storages are live: the conv output (2 frames × 8 ch × 4 B), `cat_1` (the 4-frame `c2` buffer, still needed for the new state), `narrow_1` (the new `c1` state — a view that keeps the 8-frame `cat` storage of 32 B alive), `pad_1` (a fresh 128 B copy: `F.pad` with `[0, 0]` still allocates), `relu` (needed later by the sync block), the incoming sync state (96 B — a view of last call's 3-frame `cat_2`), and `s4_gru_h`: `64 + 128 + 32 + 128 + 64 + 96 + 64 = 576`. `per_orig` attributes this maximum to `c2` (`live_bytes = 576` in the table), and `tests/test_report.py:28-40` bounds the peak from below by `chunk + keeping + widest intermediate`.

### 3.4 `verify_equivalence` and `run` with explicit chunk sizes

```python
from streamization.runner import verify_equivalence
print(verify_equivalence(gm, r, x, chunk_sizes=[3, 0, 9, 100, 1, 143]))
print(verify_equivalence(gm, r, x, hops=(1, 4, 12, 64)))
print(tuple(r.runner().run(x, chunk_sizes=[3, 0, 9, 100, 1, 143]).shape), tuple(model(x).shape))
try:
    r.runner().run(x, chunk_sizes=[100, 100])
except AssertionError as e:
    print("AssertionError:", e)
```

```
2.9802322387695312e-08
5.960464477539063e-08
(1, 64, 4) (1, 64, 4)
AssertionError: chunk_sizes must sum to the sequence length
```

An empty chunk (`0`) and a 143-frame chunk in the same run give the offline result to `3e-8`; `hops=(1, 4, 12, 64)` is what `examples/crnn.py:62` prints as `max err over several hops`.

## 4. Exercises

**E1.** Create the CRNN runner with `batch_size=2`, feed 64 chunks of 4 frames from a `(2, 1, 256)` input and sum the state bytes. Why does the result differ from `report.keeping_bytes`?

<details><summary>Answer</summary>

The measured total is `352 = 2 × 176`. Every state has a `'B'` entry, and `bytes_steady` substitutes `example_batch = 1` (`temporal.py:77-92`, `analysis.py:397-400`); the report is per example batch, the runner allocates the real batch through `concrete_shape(frames, batch_size)`.

```python
x2 = torch.randn(2, 1, 256); run = r.runner(batch_size=2)
for k in range(0, 256, 4):
    run.feed(x2[..., k:k + 4])
print(sum(s.numel() * s.element_size() for s in run.states), r.analysis.keeping_bytes)
```

```
352 176
```
</details>

**E2.** Stream `lstm_returns_state_tuple` (`model_zoo/rnn.py:42-52`, returns `y * 2, (h, c)`) in chunks of 5 and `concat_outputs` the results. What is `result.output_time_dims`, which chunk supplies `h` and `c`, and do they match offline?

<details><summary>Answer</summary>

`output_time_dims == (1, (None, None))`: `y` is concatenated along dim 1, `h` and `c` are taken from the **last** element of `outs` — the `flush()` output, whose gated states equal those after the last real chunk (`runner.py:142`). `y (1, 30, 4)`, `h (1, 1, 4)`, and `allclose` is `True` for all three; `outs[0][1][0]` (the `h` after chunk 0) is different from the final `h`.

```python
from model_zoo import by_name
from streamization.runner import concat_outputs
e = by_name("lstm_returns_state_tuple"); ml, xl = e.build(), e.example_input()
rl = streamize(ml, xl, time_dim=e.time_dim)
print(rl.output_time_dims)
run = rl.runner(); outs = [run.feed(xl[:, k:k + 5]) for k in range(0, 30, 5)]; outs.append(run.flush())
y, (h, c) = concat_outputs(rl, outs); yo, (ho, co) = ml(xl)
print(tuple(y.shape), tuple(h.shape), torch.allclose(y, yo, atol=1e-6), torch.allclose(h, ho, atol=1e-6), torch.allclose(c, co, atol=1e-6), torch.equal(outs[0][1][0], h))
```

```
(1, (None, None))
(1, 30, 4) (1, 1, 4) True True True False
```
</details>

**E3.** For the two-conv toy of ch01 (`Conv1d(1, 4, k=3, p=1) → ReLU → Conv1d(4, 1, k=3, p=1)`), read `receptive_field`, `effective_stride`, `effective_padding` and `lookahead` from the report and write the input interval of output frame `j` in the google-research form.

<details><summary>Answer</summary>

`rf = 5`, `S = 1`, `effective_padding = 2`, `lookahead = 2` (`a = −2`, `b = 2`). Output `j` reads `[j·S − padding, j·S − padding + rf − 1] = [j − 2, j + 2]`, the same interval as `[j·S + a, j·S + b]`. The table also shows `working buffer = 124 bytes (peak at node 'cat_1')` and `keeping buffer = 40 bytes`.

```python
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
rep = streamize(m, torch.randn(1, 1, 12)).analysis
print(rep.receptive_field, rep.effective_stride, rep.effective_padding, rep.lookahead, rep.keeping_bytes, rep.working_bytes, rep.working_peak_node)
```

```
5.0 1 2 2.0 40 124 cat_1
```
</details>

**E4.** `_LiveTracker` records 32 bytes for the placeholder `s0_c1_fifo` although the state holds 4 frames of one float (16 bytes). Where do the other 16 bytes come from, and is the peak still a fair measure?

<details><summary>Answer</summary>

The state returned by the previous call is `narrow_1 = cat.narrow(2, mul, sub_2)` — a view of the 8-frame `cat` buffer (4 FIFO + 4 new frames = 32 B). The tracker records `untyped_storage().nbytes()`, i.e. the whole buffer the view keeps alive, which is what the process really holds. It is a fair (if conservative) measure of live memory; a deployment that wants exactly 16 B would `.clone()` the state or run the static-shape graph of the README roadmap.
</details>

## Next

[Chapter 15 — The model zoo and the test suite](ch15_model_zoo_and_tests.md): how `assert_streams_equal`, the closed-form / autograd checks and the fuzzer exercise everything from ch07 to ch14 on 93 models.
