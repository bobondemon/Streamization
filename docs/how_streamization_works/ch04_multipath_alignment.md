# Chapter 4 — Multi-path networks and branch alignment

[← Table of contents](table_of_content.md) · 中文版：[ch04_multipath_alignment_zh.md](ch04_multipath_alignment_zh.md) · Next: [Chapter 5 — Fractional frame rates and the minimal hop](ch05_fractional_rates_and_min_hop.md)

## Goal

* Master Distill's alignment criteria for multi-path networks (Eq. 11–12: equal effective stride, equal centre), and why "$\mathrm{rf}$ = the max over paths" only makes sense when they hold.
* See how this repo handles merge nodes: the `SYNC` classification, `AlignmentError` for unequal $S$, $a = \min,\ b = \max$, and the `MISALIGNED` flag in the report.
* Understand the second problem that only streaming has: branches with different lookahead emit their frames at different times, so a merge node needs one delay line per branch.
* Work two examples by hand: the README's misaligned network, and the CRNN's residual `add` (aligned, yet still needing a 1-frame delay line).

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md) ($S, a, b$, the anchor, lookahead, the centre of Eq. 10).

## 1. Concept

So far every network has been a chain. Real models often **merge** paths: a residual `y = f(x) + x`, a channel-wise `cat([x, f(x)])`, a gating `f(x) * g(x)`. A merge node has several time-bearing inputs, each carrying its own $(S, a, b)$. This chapter answers two questions: what the merge node's $(S, a, b)$ is (§1.1–1.2), and how, when streaming, a merge node waits until all its branches have caught up (§1.3–1.4).

### 1.1 Distill: when may two paths be merged?

Distill's algorithm walks **backwards** from the output (chapter 3), so on reaching a merge point every path $i$ already carries its own effective stride $S^{(i)}$, effective padding $P^{(i)}$ and size $r^{(i)}$. The article requires every pair of paths $i, j$ to have an equal effective stride and an equal receptive-field centre:

$$S^{(i)} = S^{(j)} \tag{11}$$

$$-P^{(i)} + \frac{r^{(i)} - 1}{2} = -P^{(j)} + \frac{r^{(j)} - 1}{2} \tag{12}$$

Eq.(12) is chapter 3's Eq.(10) without the $u_L \cdot S_0$ term (which is the same on both paths once Eq.(11) holds). When both hold, the paths' receptive fields nest around one common centre, and the merge node's receptive field is the **largest** of them: $r = \max_i r^{(i)}$.

What each condition guards against:

* **Eq.(11) fails**: one branch's output frame $j$ corresponds to input position $j \cdot S_1$, the other's to $j \cdot S_2$. An element-wise add sums features of different input positions, and the error grows with $j$. That is not a meaningful time-series operation.
* **Eq.(12) fails**: the two branches' windows are offset by a constant. Say one reads $[j, j + 2]$ and the other $[j - 1, j + 1]$: the merged output depends on their union $[j - 1, j + 2]$, **4** frames, not $\max(3, 3) = 3$, and that window is no longer centred on the anchor. Such a model is still a well-defined function; "$\mathrm{rf} = \max$" just underestimates it (§3.1 shows this with autograd).

Hence the article's advice to check both conditions and to report "$\mathrm{rf} = \max$" only for networks that satisfy them.

### 1.2 This repo: the `SYNC` node

**Which nodes are `SYNC`.** An element-wise op (`add`, `mul`, a channel-wise `cat`, ...) with **two or more distinct** time-bearing inputs is classified as `SYNC`; one with a single time-bearing input (e.g. `x * 0.5`, `x + bias`) stays `POINTWISE`.

The repo does the same bookkeeping *forwards* with $(S, a, b)$ (chapter 3), so on reaching a `SYNC` node each input already carries its own triple:

* **Eq.(11)** becomes: all time-bearing inputs must have the same $S$, otherwise an `AlignmentError` is raised. In practice this error is almost unreachable: two branches with different $S$ produce outputs of *different lengths* from the same input, so the offline model itself fails in the element-wise op (§3.3), and streamization catches that when it test-runs the model before the analysis. `AlignmentError` is the last line of defence.
* **Eq.(12)** becomes: the inputs' centres $(a_i + b_i)/2$ should be equal (chapter 3: $-P + (r - 1)/2 = (a + b)/2$). If they are not, the offline model is still a well-defined function, so the repo does **not** reject it; it *flags* the node as `MISALIGNED` in the report.
* Aligned or not, the merge node's offsets are the **union interval**: $a = \min_i a_i$, $b = \max_i b_i$. When the centres agree this reduces to Distill's $\mathrm{rf} = \max$; when they do not, it is larger than the $\max$, exactly as in the example of §1.1.

### 1.3 Delay lines

Streaming brings a second problem that offline arithmetic does not have: **branches emit their frames at different times**.

Chapter 3 showed that to compute output frame $j$, a node needs the input up to $j \cdot S + b$. So a branch with a larger $b$ has to wait longer. Write $N_i(T)$ for "the number of frames branch $i$ has emitted after $T$ input frames". How it is computed: each node derives it recursively from its input's frame count (the network input has $T$; window, upsample, merge … each have a rule), see [chapter 6 §1.2](ch06_exact_fifo_semantics.md); only a chain of windows has the closed form $N(T) = \max(0, \lfloor (T - 1 - b)/S \rfloor + 1)$. Take the CRNN's residual `add = relu_1 + relu` (both at $S = 2$):

* `relu` has $b = 2$: its frame $j$ can be computed once the input reaches $2j + 2$.
* `relu_1` goes through one more layer `c2` and has $b = 4$: its frame $j$ has to wait for input $2j + 4$.

So after the same $T$ input frames, `relu` has always emitted 1 frame more than `relu_1` ($(4 - 2)/S = 1$). But frame $j$ of `add` needs frame $j$ of *both* branches, so it can only keep pace with the slower one:

* the merge point emits $N(T) = \min_i N_i(T)$ frames;
* the faster branch's extra $N_i(T) - N(T)$ frames (the **surplus**) are held in a small FIFO until the slower branch catches up. That FIFO is the **delay line**, with role `sync` in the state table.

Points to note:

* The delay is measured in frames of *that branch*; in steady state it is about $(b_{\max} - b_i)/S$ frames (exactly that when it divides evenly). The library does not use this approximation: it simulates $N_i(T)$ for $T = 0, 1, 2, \dots$ to get exact values (chapters 6 and 11 cover the simulation).
* **Misalignment and delay are different things.** The flag is about the centres of the *offline* receptive fields; the delay line is about *ordering in time when streaming* and depends only on the $b$s. The CRNN's `add` has branches $[-4, 4]$ and $[-2, 2]$, both centred at 0 (aligned), yet needs a 1-frame delay (§3.2); conversely, two branches with the same $b$ but different centres are flagged `MISALIGNED` yet need no delay line at all (the causal blocks of exercise E1).
* If every branch emits its frame $j$ as soon as the input reaches $j \cdot S + b$ (true when a branch has no stride or upsample along the way), $N_i(T)$ depends only on $S$ and $b$. At a merge point the $S$ are equal (Eq. 11), so in that case equal $b$ means no surplus at all, and the merge point is an ordinary element-wise op with no state. But "the input reaches $j \cdot S + b$" is only a necessary condition: a stride or upsample inside a branch makes it emit frames in batches. In `x + u(c(x))` with `c = Conv1d(k=1, s=2)` and `u = Upsample(2)`, for example, both branches have $S = 1$ and $b = 0$. But a window counts with $k_{\mathrm{fwd}} = \max(k_{\mathrm{eff}}, s)$ (chapter 6 §1.2); `c` has $k_{\mathrm{fwd}} = \max(1, 2) = 2$, so it waits for a whole 2-frame block before emitting (at $T = 1$, $N = \lfloor (1 - 2)/2 \rfloor + 1 = 0$), and `u` has $N = 2 \cdot N_{\mathrm{in}}$, emitting 2 frames at a time. So `x` is 1 frame ahead at odd $T$, and there is still a `sync` state of at most 1 frame during warm-up (0 in steady state). This is why the library simulates $N_i(T)$ instead of relying on $b$.

### 1.4 What the streaming graph does at a sync node

§1.3 computed *how many frames* a delay line holds; this section is about *how frames go in and come out* on each call.

**What each call receives.** Say $T'$ input frames had been fed when the previous call ended, and $T$ when this one ends. What branch $i$ delivers to the merge point on this call, `new_i`, is only the frames *computed on this call*: frames $N_i(T'), \dots, N_i(T) - 1$. The branches may deliver different numbers of new frames, starting at different frame indices, so `new_1 + new_2` cannot simply be added.

**The procedure.** On every call the merge point does four things:

```
1. for every branch i:   buf_i = cat(delay_i, new_i)    # a branch with a delay line puts the frames left last time in front; otherwise buf_i is new_i
2. m = min_i len(buf_i)                                 # the number of frames every branch has this time
3. for every branch i:   take the first m frames of buf_i;
                         the remaining len(buf_i) − m frames become the new delay_i
4. output = the original op (e.g. +) applied to every branch's first m frames
```

**Why "take the first m frames" aligns them.** The key is an invariant: at the start of every call, the first frame of every `buf_i` is frame $N(T')$, the next frame the merge point will output.

* A branch without a delay line: its surplus is always 0, i.e. $N_i(T') = N(T')$, so the first frame it computes on this call is exactly frame $N(T')$.
* A branch with a delay line: `delay_i` holds frames $N(T'), \dots, N_i(T') - 1$, left unused last time, and the new frames are appended after them (`cat` puts the old ones in front, in FIFO order).

So every `buf_i` holds frames $N(T'), \dots, N_i(T) - 1$, and position $k$ is frame $N(T') + k$ in every branch: taking the first $m$ frames *by position* is the same as aligning *by frame index*. It follows that:

* $m = \min_i \mathrm{len}(\mathrm{buf}_i) = N(T) - N(T')$, exactly the number of frames the merge point should emit on this call. $m$ is not a constant: it changes during warm-up and can even be 0 (the op then runs on length-0 tensors and outputs 0 frames), so the generated code computes it at run time with `size` and `min`.
* Branch $i$ has $\mathrm{len}(\mathrm{buf}_i) - m = N_i(T) - N(T)$ frames left, exactly the surplus of §1.3, and the first frame left is frame $N(T)$, so the invariant still holds when the next call starts. This is also why the analysis knows the delay line's size in advance: its frame count at every moment is the `surplus` array.

**The CRNN, call by call.** The CRNN's hop is 4 (each call feeds 4 input frames); look at `add = relu_1 + relu`. From the `counts` in §3.2, at $T = 4, 8, 12$ `relu` has emitted 1, 3, 5 frames in total, and `relu_1` 0, 2, 4. Written out as frame indices:

| call | input frames | new `relu` frames | `buf_relu` | new `relu_1` frames (= buf) | $m$ | `add` output | new delay line |
|---|---|---|---|---|---|---|---|
| 1 | 0–3 | 0 | 0 | — | 0 | — | 0 |
| 2 | 4–7 | 1, 2 | 0, 1, 2 | 0, 1 | 2 | 0, 1 | 2 |
| 3 | 8–11 | 3, 4 | 2, 3, 4 | 2, 3 | 2 | 2, 3 | 4 |

(Every number in the table is a frame index of that branch.) On the first call `relu_1` has no frames yet, $m = 0$, and `relu`'s frame 0 goes into the delay line whole. From then on `relu`'s buf has 3 frames and `relu_1` has 2; the first 2 frames of both have the same indices, `add` adds them, and `relu`'s newest frame waits for the next call. Running the streaming graph 4 frames at a time and comparing `s2_add_sync_relu` after each call with the offline `relu` shows it holds frames 0, 2, 4, 6, 8 in turn, matching the table.

**The generated code.** The CRNN's generated streaming code (`examples/output/crnn/report.txt:62-70`, without the `= None` that free variables) is those four steps. `relu` has a delay line, `s2_add_sync_relu`; `relu_1` has none:

```python
size_2 = relu_1.size(2)                                   # branch relu_1: no delay line, buf is itself
cat_2 = torch.cat([s2_add_sync_relu, relu], 2)            # branch relu: buf = cat(delay line, new frames)
size_3 = cat_2.size(2)
min_1 = min(size_2, size_3)                               # m
narrow_4 = relu_1.narrow(2, 0, min_1)                     # first m frames of branch relu_1
narrow_5 = cat_2.narrow(2, 0, min_1)                      # first m frames of branch relu
sub_6 = size_3 - min_1
narrow_6 = cat_2.narrow(2, min_1, sub_6)                  # the rest → new delay line (returned for the next call)
add_2 = narrow_4 + narrow_5                               # the original add
```

Note that `relu_1` has no "the remaining frames become the new delay line" step: its surplus is always 0, so `size_2 - min_1` is always 0, and the builder emits code like `narrow_6`, which takes out the remaining frames, only for branches with a delay line (`builder.py:134-135`). The builder's `emit_sync` generates this code; chapter 12 §1.8 walks through it line by line.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| `SYNC` vs `POINTWISE` | `streamization/registry/handlers/helpers.py:50-78` `elementwise_spec` (the decision at `:166-167`) | `SYNC` iff > 1 distinct time-bearing input |
| time axes right-aligned | `registry/handlers/helpers.py:59-63` | every input's time dim must be the same distance from the right (exercise E4) |
| inputs without a time axis | `registry/handlers/helpers.py:64-73` | must have size 1 at the time position (broadcastable) |
| Eq.(11): equal `S` | `streamization/analysis.py:123-126` | `AlignmentError` |
| union interval | `streamization/analysis.py:127-129` | `a = min`, `b = max` |
| counts and surplus | `streamization/analysis.py:207-216` | `N = min`, one `sync` state per branch with surplus > 0 |
| centres and the flag | `streamization/analysis.py:55-71` `sync_details` | `centre = (a + b)/2`, `misaligned`, `centre_spread` |
| report line | `streamization/report.py:202-210` | `-> aligned` / `-> MISALIGNED centres (spread ...)` |
| `AlignmentError` | `streamization/errors.py:27-33` | |
| copied as usual when no delay is needed | `streamization/builder.py:45` | `needs_sync == False` → an ordinary op (chapter 12) |
| streaming code of the delay line | `streamization/builder.py:254-278` `emit_sync` | the pseudo-code of §1.4; chapter 12 §1.8 |
| tests | `tests/test_sync.py:9-19, 22-32, 61-70`, `tests/test_analysis.py:49-65, 77-112`, `tests/test_report.py:54-77` | |
| zoo models | `model_zoo/residual.py:9-18` `ResBlock`, `:26-28` mixed causal / non-causal, `:75-87` strided branches | |

**Classification.** The registry calls `elementwise_spec` for every element-wise op. In it, `ta` is the list of time-bearing inputs (each entry is `(input node, its time dim)`). The first half of the function does two layout checks (rows 2 and 3 of the table above); the last lines decide the kind:

```python
# streamization/registry/handlers/helpers.py:74-78
names = {a.name for a, _ in ta}
kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
spec.extra["time_inputs"] = [(a.name, t) for a, t in ta]
return spec
```

It counts a set of *names*, so `x + x` is one input and stays `POINTWISE`.

**The receptive-field rule.** In chapter 3's `_pass_rf`, `ins` is the node's list of time-bearing inputs (each entry is `(NodeInfo, time dim)`), `src` the first one, and `S, a, b` start as its values:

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

The first three lines are Eq.(11), the last three the union interval.

**Counts and delay lines.** The analysis' second pass computes each node's `counts`: `N(T)` for `T = 0, 1, …, T_max`, as a numpy array (chapter 11). The merge rule is exactly §1.3:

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

* `N` is the element-wise min of the branches' `counts`; `surplus` is each branch's extra frames (also an array), kept in `sync_surplus` for the report.
* Only a branch whose surplus is ever above 0 needs a delay line: `needs_sync = True`, and `_mk_state` registers a state with role `sync`. Its size is the `surplus` array (steady and maximum are derived from it); it starts with 0 frames, value 0.0.
* If no branch needs a delay line, `needs_sync` stays `False` and the builder copies the node as an ordinary op (`builder.py:45`).

**Centres and the flag (Eq. 12).** The report's "branch alignment" section comes from `sync_details`, for every branch of every merge point:

```python
# streamization/analysis.py:63-70
for src, surplus in info.sync_surplus.items():
    i = self.infos[src]
    centre = None if i.a == NEG_INF else (i.a + i.b) / 2
    branches.append({"input": src, "a": i.a, "b": i.b, "centre": centre,
                     "delay_steady": int(surplus[self.T_max]), "delay_max": int(surplus.max())})
centres = {b["centre"] for b in branches if b["centre"] is not None}
out.append({"node": name, "S": info.S, "branches": branches, "misaligned": len(centres) > 1,
            "centre_spread": (max(centres) - min(centres)) if centres else Fraction(0)})
```

* `centre = (a + b)/2`; after an RNN `a = −∞`, there is no centre and it takes no part in the comparison.
* `delay_steady` is the surplus at the last simulated instant (`T_max`, well into steady state), `delay_max` its maximum over the whole simulation.
* More than one distinct centre means `misaligned`; `centre_spread` is the largest minus the smallest centre.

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
------ --------- - - -- -- - ---- -- - -- --------- ------- -------- ------------ ------------- ----------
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

`a + b + x` is traced as two binary `add`s: `add = relu + relu_1`, `add_1 = add + x`. By hand (the modules `a`, `b` are in code font, the offsets $a$, $b$ in math font):

* Branch 1: `F.pad(x, (0, 2))` is a window `(k=1, s=1, pl=0, pr=2)` with $S = 1,\ a = 0,\ b = 0$ (right padding does not affect the receptive field, chapter 3 §1.1); then the unpadded module `a = Conv1d(k=3)`: $a = 0$, $b = 0 + (3 - 1 - 0) = 2$.
* Branch 2: the module `b = Conv1d(k=3, p=1)`: $a = -1$, $b = 1$.
* `add`: the same $S = 1$ (Eq. 11 holds); centres $(0 + 2)/2 = 1$ vs $(-1 + 1)/2 = 0$ (Eq. 12 fails, spread 1) → `MISALIGNED`. The union is $a = \min(0, -1) = -1$, $b = \max(2, 1) = 2$, $\mathrm{rf} = 4$ (Distill's $\mathrm{rf} = \max = 3$ is wrong here, §1.1).
* `add_1`: $[-1, 2]$ (centre $1/2$) meets `x`'s $[0, 0]$ (centre 0) → misaligned again, spread $1/2$; $\mathrm{rf}$ is still 4, lookahead 2.

`tests/test_report.py:54-77` asserts exactly these centres, delays and spreads on an equivalent model.

**Where the delay lines come from.** Look at the branches' `counts` (§2):

```python
an = res.analysis.analysis
for n in ("x", "relu", "relu_1", "add"):
    print(f"{n:6s}", an.infos[n].counts[:9].tolist())
print({k: v[:9].tolist() for k, v in an.infos["add"].sync_surplus.items()})
print({k: v[:9].tolist() for k, v in an.infos["add_1"].sync_surplus.items()})
```

```
x      [0, 1, 2, 3, 4, 5, 6, 7, 8]
relu   [0, 0, 0, 1, 2, 3, 4, 5, 6]
relu_1 [0, 0, 1, 2, 3, 4, 5, 6, 7]
add    [0, 0, 0, 1, 2, 3, 4, 5, 6]
{'relu': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'relu_1': [0, 0, 1, 1, 1, 1, 1, 1, 1]}
{'add': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'x': [0, 1, 2, 2, 2, 2, 2, 2, 2]}
```

With $S = 1$, frame $j$ waits for input $j + b$, so after $T$ frames $T - b$ frames are out: `relu` ($b = 2$) has $T - 2$, `relu_1` ($b = 1$) has $T - 1$ — one frame ahead, held in the delay line `s3_add_sync_relu_1` (steady 1). `x` has emitted all $T$ frames and `add` only $T - 2$, so `x` is 2 frames ahead: `s4_add_1_sync_x` (steady 2).

Feeding it one frame at a time shows the delay lines filling during the first two calls and staying constant after that. `res.runner()` builds a small object that keeps the states; `feed(chunk)` calls the streaming forward once and updates `run.states` (chapter 14):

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

The states are `s0_pad_fifo, s1_a_fifo, s2_b_fifo, s3_add_sync_relu_1, s4_add_1_sync_x`, and the last dim of each shape is its number of frames: the last two are the 1-frame and 2-frame delay lines. The first two calls emit 0 frames (lookahead 2), every later call 1. The result is still exact — misalignment is a property of the *offline* model, and the streaming graph reproduces it faithfully.

**What "misaligned" means for the receptive field.** Take the same two convs without the ReLUs (same weights) and ask autograd which input frames each output frame reads (`empirical_dependencies`, see chapter 3 §2):

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import empirical_dependencies
class Lin(Mis):
    def forward(self, x):
        return self.a(F.pad(x, (0, 2))) + self.b(x) + x
m2 = Lin().eval(); m2.load_state_dict(m.state_dict())
deps = empirical_dependencies(m2, x, 2, 2)
print([(j, sorted(deps[j])) for j in range(5)])
```

```
[(0, [0, 1, 2]), (1, [0, 1, 2, 3]), (2, [1, 2, 3, 4]), (3, [2, 3, 4, 5]), (4, [3, 4, 5, 6])]
```

Every inner output ($j \ge 1$) reads $[j - 1, j + 2]$: the padded branch reads $[j, j + 2]$, the symmetric one $[j - 1, j + 1]$, 4 frames in their union — the report's $\mathrm{rf} = 4$, *not* Distill's $\max(3, 3) = 3$ (for $j = 0$ the left end is cut off by the start of the sequence).

Why drop the ReLUs: a ReLU has zero gradient wherever its input is negative, and autograd then "misses" those dependencies. With the original `m` on the same `x`, every $j = 0, \dots, 4$ loses its rightmost frame. That is why the empirical check in `tests/test_analysis.py` uses only linear models (`LINEAR_MODELS`) and always asserts just "actual dependencies ⊆ the formula's interval" (`tests/test_analysis.py:179`).

### 3.2 The CRNN's `add`: aligned, yet delayed

`examples/output/crnn/report.txt:20`:

```
  add: relu_1 [-4, 4] centre=0 delay=0 | relu [-2, 2] centre=0 delay=1  -> aligned
```

Both branches have $S = 2$ and centre 0 (Eq. 11 and 12 hold), so the union $[-4, 4]$ is Distill's $\mathrm{rf} = \max(9, 5) = 9$. But as §1.3 said, `relu` ($b = 2$) emits a frame earlier than `relu_1` ($b = 4$):

```python
import sys; sys.path.insert(0, "examples")
import torch.fx as fx
from crnn import CRNN
torch.manual_seed(0)
ac = streamize(fx.symbolic_trace(CRNN().eval()), torch.randn(1, 1, 256)).analysis.analysis
for n in ("relu", "relu_1"):
    print(f"{n:7s}", ac.infos[n].counts[:13].tolist())
print("surplus", ac.infos["add"].sync_surplus["relu"][:13].tolist())
```

```
relu    [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
relu_1  [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
surplus [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

Checking by hand: `relu`'s frame $j$ waits for input $2j + 2$, i.e. $T \ge 2j + 3$, so frame 0 comes out at $T = 3$, frame 1 at $T = 5$, …; `relu_1` waits for $2j + 4$, 2 input frames later, i.e. 1 of its own frames later. So from $T = 3$ on, `s2_add_sync_relu` holds 1 frame of `relu` (8 channels × 1 frame × 4 bytes = 32 bytes) — the `state_frames = 1, keeping_bytes = 32` of the report's `add` row. The streaming code it produces is the snippet of §1.4.

### 3.3 Different `S`: caught before the analysis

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

One branch has $S = 2$, the other $S = 1/2$, i.e. lengths 20 and 80: the offline model cannot even run. `streamize` test-runs the model before the analysis (chapter 8) and reports an `AxisTrackingError` naming `cat`.

Branches with matching strides, on the other hand, are no problem at all: `Conv1d(k=2, s=2)` + `AvgPool1d(2)` (`tests/test_analysis.py:89-99`) merge at $S = 2$ with equal $b$, so no delay line is needed; the same goes for two `Conv1d(k=3, p=1)` branches (`tests/test_sync.py:22-32`), which have no `sync` state — the streaming graph contains a plain `add`.

## 4. Exercises

**E1.** `model_zoo/residual.py:9-18`'s `ResBlock(c, k, causal)` computes `x + relu(bn(conv(pad(x))))`, padding `(k − 1, 0)` when causal and `(k//2, k − 1 − k//2)` otherwise. Take $k = 4$, non-causal: compute both branches' $[a, b]$, the centre spread and the delay line. Is the node flagged?

<details><summary>Answer</summary>

Padding `(2, 1)`: the conv branch has $a = -2$, $b = 0 + (4 - 1 - 2) = 1$, centre $-1/2$; the identity branch $[0, 0]$, centre 0. Spread $1/2$ → flagged `MISALIGNED` (an even kernel can never be centred). The identity branch's $b = 0$ is smaller than the conv branch's $1$, so it is 1 frame ahead: it gets a 1-frame `sync` state (`streamize(ResBlock(4, 4).eval(), torch.randn(1, 4, 48))` gives `s2_add_sync_x`, steady 1 frame).

Running `residual_causal_and_noncausal` (`model_zoo/residual.py:26-28`, blocks `k=3 causal → k=4 → k=7 causal`) prints three flagged merge points: `add` (spread 1, delay 0), `add_1` (the `k=4` block: `add [-2, 0] centre=-1 delay=1 | relu_1 [-4, 1] centre=-3/2`, spread $1/2$) and `add_2` (spread 3, delay 0). Only the `k=4` block needs a delay line (`s4_add_1_sync_add`, 1 frame): in a causal block both branches have the same $b$, so they are misaligned in *centre* ($-(k - 1)/2$ vs 0) but never in *time* — this is §1.3's "misalignment and delay are different things".
</details>

**E2.** Why does the report compute the centre as $(a + b)/2$ rather than Distill's $-P + (r - 1)/2$?

<details><summary>Answer</summary>

They are equal: $-P = a$ and $r = b - a + 1$, so

$$-P + \frac{r - 1}{2} = a + \frac{b - a}{2} = \frac{a + b}{2}$$

The repo's form also works for the merge node itself (the union interval) and stays a `Fraction` along fractional-rate paths.
</details>

**E3.** In the misaligned example, `add_1` shows `delay=2` for `x`. If the operands are reordered as `x + relu(...) + relu(...)`, predict the delays, then check.

<details><summary>Answer</summary>

Delays depend only on differences in lookahead, not on operand order: the first `add` (`x + relu`) gets `x` delay 2 and `relu` delay 0; the second (`add + relu_1`) gets `relu_1` ($b = 1$) delay 1. The report prints `add: x [0, 0] centre=0 delay=2 | relu [0, 2] centre=1 delay=0` and `add_1: add [0, 2] centre=1 delay=0 | relu_1 [-1, 1] centre=0 delay=1`; the states are `s2_add_sync_x` (2 frames) and `s4_add_1_sync_relu_1` (1 frame) — the same 3 frames of delay, just attached to different nodes. Both nodes are still flagged.
</details>

**E4.** `tests/test_sync.py:61-70` computes `x * y.unsqueeze(1) + y[0]` with `x` of shape `(B, C, T)` and `y` of shape `(B, T)`, so the three operands are `(B, C, T)`, `(B, 1, T)` and `(T,)`. (a) Is the final `add` `SYNC` or `POINTWISE`? (b) How does `elementwise_spec` make sure the time axis of `(T,)` lines up with the other operands? (c) What happens with a fixed-length constant instead, `x + torch.ones(1, 1, 30)` (the input length is also 30)?

<details><summary>Answer</summary>

(a) `SYNC`: its two inputs `mul` and `getitem` (`y[0]`) both carry the time axis and are different nodes. Their $b$s are equal, so no delay line is needed.

(b) `registry/handlers/helpers.py:59-63`: every time-bearing input's time dim must be the same distance from the *right* as the output's (`r − t == out_rank − out_t`). For `(T,)` that is $1 - 0 = 1$, for `(B, C, T)` $3 - 2 = 1$: equal — which matches PyTorch's right-aligned broadcasting rule.

(c) Offline it runs at length 30, but when streamize test-runs the model at another length it fails:

```
AxisTrackingError node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (60) must match the size of tensor b (30) at non-singleton dimension 2)
```

A constant with a fixed extent along time only makes sense for one sequence length and cannot be streamed. An input without a time axis must have size 1 at the time position (broadcastable), e.g. `x + torch.ones(1, 1, 1)`.
</details>

## Next

[Chapter 5 — Fractional frame rates and the minimal hop](ch05_fractional_rates_and_min_hop.md): transposed convolution and upsampling make $S$ fractional; what that does to $a, b$, the hop and the receptive-field bounds.
