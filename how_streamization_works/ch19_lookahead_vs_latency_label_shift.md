# Chapter 19 — Lookahead vs latency: label shifting and causal models

[← Table of contents](table_of_content.md) · 中文版：[ch19_lookahead_vs_latency_label_shift_zh.md](ch19_lookahead_vs_latency_label_shift_zh.md) · Next: [Appendix A — Formula cheat-sheet](appendix_a_formula_cheatsheet.md)

## Goal

* Separate the **structural** lookahead `b` that the analysis reports from the **real** latency a deployed model has, which also depends on *which time* each output frame is trained to describe.
* See that shifting the training labels by `d` frames gives latency `b − d`, and that `d = b` turns any network into a causal model, exactly equivalent to rewriting every padding as left padding.
* Understand what is traded away (future context), the boundary subtlety, and what happens when `b` is not a multiple of the output stride `S`.

Prerequisites: [Chapter 3](ch03_receptive_field_single_path.md) (`[j·S + a, j·S + b]`, the anchor `j·S`), [Chapter 4](ch04_multipath_alignment.md) (the receptive-field centre `(a + b)/2`), [Chapter 6](ch06_exact_fifo_semantics.md) (lookahead, warm-up, `flush()`, the CRNN of §3.3). Exercise E4 uses the Demucs dns48 of [Chapter 16](ch16_case_study_demucs_dns48.md).

## 1. Concept

### 1.1 What the report's `lookahead` does and does not say

`lookahead = max(b, 0)` (`temporal.py:147-149`) is a statement about the *graph*: output frame `j` is a function of net-input frames up to `j·S + b`, so the streaming graph cannot emit it before that input frame has arrived. The analysis knows nothing about what output frame `j` *means*. Whether "output `j`" is the answer for time `j·S`, for time `j·S + b`, or for anything else is decided by the training targets, not by the architecture.

Real latency is therefore

```
latency (in input frames)  =  b − d          where d = the time the label of output j sits at, relative to the anchor j·S
```

plus the buffering of the hop (a frame is only processed when the chunk containing it arrives) and the compute time. The Demucs example of ch16 §1.4 (the line printed by `examples/demucs_dns48.py:100`) writes it as *algorithmic latency = lookahead + hop*, which is the `d = 0` reading.

### 1.2 Shifting the labels by `d`

Output `j` reads `[j·S + a, j·S + b]`. Train it to predict the target at time `j·S + d`:

| `d` | what output `j` has seen beyond its label time | latency | comment |
|---|---|---|---|
| `0` | `b` frames of the future | `b` | the default reading of the report |
| `0 < d < b` | `b − d` frames | `b − d` | a latency / accuracy knob |
| `d = b` | nothing: only the present and the past | `0` | a **causal** model |
| `d > b` | nothing, and the label is `d − b` frames ahead | negative | a forecaster; accuracy drops further |

So the answer to "does lookahead 6 mean 6 frames of latency?" is *only if the labels are aligned with the anchor*. With labels shifted by 5 the same weights, graph and streaming code give 1 frame of latency; with 6, zero.

### 1.3 `d = b` is exactly causal padding

Take a chain of windows with symmetric padding. Relabelling the outputs by `+b` is the same function as replacing every layer's `(pl, pr)` by `(pl + pr, 0)`: for a single conv with kernel `k` and padding `k//2`, output `j` reads `x[j − k//2 … j + k//2]`; a left-padded conv with padding `k − 1` produces, at index `j + k//2`, the very same window. Composing layers composes the shifts, and the total shift is `b`. This is why a "causal TCN" (temporal convolutional network: a stack of 1-D convs along time, such as the zoo's `conv_causal_tcn`) is nothing but a non-causal TCN whose outputs are read `b` frames later.

Consequently there is **no free lunch**: the network trained with `d = b` has exactly the receptive field `[a − b, 0]` of the causal version. It cannot see the future, and its accuracy equals that of a causal model of the same context, not that of the non-causal one. The non-causal architecture's advantage (future context) is precisely what `d` trades for latency, one frame per frame. The choice is therefore purely practical:

* **change the paddings** to causal: the report says `lookahead = 0`, the streaming graph needs no `flush()` for real outputs, and latency is visible in the analysis;
* **keep the architecture and shift the labels**: no change to the model definition (handy with an existing training pipeline), but the report's `lookahead` must be read as `b − d` by you.

### 1.4 Two subtleties

**Boundaries.** The equivalence of §1.3 is exact in the interior of a sequence but not at its ends: at output `j = 0` the symmetric model's second layer reads its own *zero* padding, whereas the causal model at index `b` reads `relu(conv1(zero-padded x) + bias) ≠ 0` for those positions. It is the same effect that makes `flush()` necessary (ch06 §1.4): padding must be injected *per layer*, not at the network input. Training with shifted labels therefore trains a model that differs from the causal one only in a few frames at the start of a sequence (at most `b`; in §3.1 only `j = 0`), while at the end the last `d` output frames have no label at all and must be masked. In streaming terms, with `d = b` the frames that `flush()` would emit are exactly the ones you no longer need (§3.2 measures this).

**Fractional relation between `b` and `S`.** The shift is in *input* frames, but labels are often one per *output* frame. The CRNN (`examples/crnn.py`, ch06 §3.3) has `S_out = 4` and `b = 6` (§3.4), and `6 / 4` is not an integer. Shifting by 1 output frame (4 input frames) leaves 2 frames of latency; shifting by 2 output frames (8 input frames) makes the model forecast 2 frames. To land exactly on zero either label at the input frame rate, or make the architecture causal, where the report tells you `lookahead = 0` directly. (The receptive-field *centre* `(a + b)/2` of ch04 is the other convention people use for "the time an output frame describes"; it is a different `d`, `d = (a + b)/2`.)

## 2. Where it lives in the code

Nothing in the library implements label shifting; it is a training-time decision. The relevant quantities are:

| concept | code | note |
|---|---|---|
| structural lookahead per node | `streamization/temporal.py:147-149` `NodeInfo.lookahead` | `max(b, 0)` |
| network lookahead (summary) | `streamization/analysis.py:47-49`, `:318-320` | first time-bearing output (`output_infos[0]`) |
| `b` rule for windows | `streamization/analysis.py:132-135` | `b' = b + (k_eff − 1 − pl)·S`: symmetric padding → `b > 0`, left padding `pl = k_eff − 1` → `b' = b` |
| when output `j` is emitted | `streamization/analysis.py:218` | `N = max(0, (pl + N_in − k_fwd)//s + 1)`: frame `j` exists once input `j·S + b` is in |
| `flush()` frames | `streamization/builder.py:364-367` | each layer appends its own `pr` padding frames and counts with `k_eff`; for `S = 1` this emits the last `b` frames |
| latency = lookahead + hop | `examples/demucs_dns48.py:100` (printed line `algorithmic latency`) | `d = 0` reading |
| causal padding in the zoo | `model_zoo/conv.py:9-16` `CausalBlock` (`conv_causal_tcn` at `:19-21`), `model_zoo/residual.py:9-18` `ResBlock(causal=True)` | `ConstantPad1d((k−1)·d, 0)` / `F.pad(x, (k−1, 0))` |

The one line that decides whether a layer adds lookahead:

```python
# streamization/analysis.py:132-135
elif k is Kind.WINDOW:
    info.S = S * spec.s
    info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
    info.b = b + (spec.k_eff - 1 - spec.pl) * S
```

`b` grows by `(k_eff − 1 − pl)·S`: zero for a left-padded ("causal") layer, `(k_eff − 1)/2 · S` for a symmetric one.

## 3. Worked example

### 3.1 Symmetric vs causal padding with the same weights

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
torch.manual_seed(0)

class Sym(nn.Module):                                   # Conv(k=5, p=2) → ReLU → Conv(k=3, p=1): b = 2 + 1 = 3
    def __init__(s):
        super().__init__(); s.c1 = nn.Conv1d(1, 8, 5, padding=2); s.c2 = nn.Conv1d(8, 1, 3, padding=1)
    def forward(s, x): return s.c2(torch.relu(s.c1(x)))

class Causal(nn.Module):                                # same weights, left padding (4, 0) and (2, 0)
    def __init__(s, sym):
        super().__init__(); s.c1 = nn.Conv1d(1, 8, 5); s.c2 = nn.Conv1d(8, 1, 3)
        s.c1.load_state_dict(sym.c1.state_dict()); s.c2.load_state_dict(sym.c2.state_dict())
    def forward(s, x): return s.c2(F.pad(torch.relu(s.c1(F.pad(x, (4, 0)))), (2, 0)))

sym = Sym().eval(); cau = Causal(sym).eval(); x = torch.randn(1, 1, 40)
r, rc = streamize(sym, x), streamize(cau, x)
print(r.analysis.lookahead, r.analysis.receptive_field, rc.analysis.lookahead, rc.analysis.receptive_field)
ys, yc = sym(x), cau(x)
d = (ys[..., :-3] - yc[..., 3:]).abs()[0, 0]              # sym output j  vs  causal output j + 3
print([f"{v:.2e}" for v in d[:5].tolist()], d[1:].max().item())
```

```
3.0 7.0 0.0 7.0
['1.10e-01', '0.00e+00', '0.00e+00', '0.00e+00', '0.00e+00'] 0.0
```

Same receptive field (7), lookahead 3 vs 0, and `sym[j] == causal[j + 3]` for every `j ≥ 1`. Only `j = 0` differs, by `0.11`: the symmetric model's `c2` reads a zero padding frame there, the causal model reads `relu(c1(…) + bias)` (§1.4). Reading the symmetric model's output `b = 3` frames late *is* the causal model.

### 3.2 When is output `j` available in the stream?

```python
run = r.runner(); got = 0
for t in range(6):
    got += run.feed(x[..., t:t+1]).shape[-1]
    print(f"after input frame {t}: {got} outputs (newest j = {got - 1 if got else None})")
```

```
after input frame 0: 0 outputs (newest j = None)
after input frame 1: 0 outputs (newest j = None)
after input frame 2: 0 outputs (newest j = None)
after input frame 3: 1 outputs (newest j = 0)
after input frame 4: 2 outputs (newest j = 1)
after input frame 5: 3 outputs (newest j = 2)
```

Output `j` appears when input frame `j + 3` has been fed. If `j` is the answer for time `j` (`d = 0`), it is 3 frames late; if it is trained as the answer for time `j + 3` (`d = 3`), it arrives exactly on time.

Feed the rest of the input, call `flush()`, and do the same with the causal model:

```python
got += sum(run.feed(x[..., t:t+1]).shape[-1] for t in range(6, 40))
print("sym:    streamed", got, "flush", run.flush().shape[-1])
run_c = rc.runner()
got_c = sum(run_c.feed(x[..., t:t+1]).shape[-1] for t in range(40))
print("causal: streamed", got_c, "flush", run_c.flush().shape[-1])
```

```
sym:    streamed 37 flush 3
causal: streamed 40 flush 0
```

The symmetric model's last `b = 3` frames have to be computed by `flush()` from each layer's right padding; trained with `d = 3`, their labels lie past the end of the sequence, so they are exactly the frames §1.4 says to mask and no longer need. The causal model has no right padding, emits every frame as soon as its last input arrives, and `flush()` emits nothing (§1.3, "needs no `flush()`").

### 3.3 The latency / accuracy knob, measured

Target `y_t = (x_{t−1} + x_t + x_{t+1}) / 3` with `x ~ N(0, 1)`: one frame of genuine future is needed. Train the `Sym` model (`b = 3`) with labels shifted by `d`, i.e. output `j` predicts `y_{j+d}`:

```python
def make(n=64, L=200):
    x = torch.randn(n, 1, L); return x, F.avg_pool1d(F.pad(x, (1, 1)), 3, stride=1)
def train(d, steps=600):
    torch.manual_seed(0); m = Sym(); opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(steps):
        x, y = make(); L = x.shape[-1]
        loss = F.mse_loss(m(x)[..., :L - d], y[..., d:]); opt.zero_grad(); loss.backward(); opt.step()
    torch.manual_seed(123); x, y = make(256); L = x.shape[-1]
    with torch.no_grad(): return F.mse_loss(m(x)[..., :L - d], y[..., d:]).item()
for d in range(5):
    print(f"d={d}: latency {3 - d:+d}, future context {max(3 - d, 0)}, test MSE {train(d):.4f}")
```

```
d=0: latency +3, future context 3, test MSE 0.0002
d=1: latency +2, future context 2, test MSE 0.0001
d=2: latency +1, future context 1, test MSE 0.0000
d=3: latency +0, future context 0, test MSE 0.1111
d=4: latency -1, future context 0, test MSE 0.2232
```

With one or more frames of future context the task is solved. At `d = 3` (causal) the model cannot see `x_{t+1}` and the error is exactly its variance, `(1/3)² = 1/9 = 0.1111`; at `d = 4` two terms are unseen, `2/9`. The knob is real and one frame per frame: the architecture did not change, only the meaning of "output `j`".

### 3.4 The CRNN: `b = 6`, `S_out = 4`

```python
import sys; sys.path.insert(0, "examples"); from crnn import CRNN
rr = streamize(CRNN().eval(), torch.randn(1, 1, 256))
print(rr.analysis.effective_stride, rr.analysis.lookahead)
```

```
4 6.0
```

Labels are one per output frame (every 4 input frames). Shifting by one output frame gives `d = 4`, latency `6 − 4 = 2` input frames; by two, `d = 8`, a 2-frame forecast. Zero latency needs labels at the input rate or a causal rewrite of `c1`, `c2` and `pool` (`examples/crnn.py:20-22`). By the rule of §2 their `b` increments are 2 for `c1`, `1·2 = 2` for `c2` and `1·2 = 2` for `pool`, 6 in total; move all their padding to the left:

```python
class CausalCRNN(CRNN):
    def __init__(self):
        super().__init__(); self.c1.padding = (0,); self.c2.padding = (0,)   # padded on the left by F.pad in forward instead
    def forward(self, x):
        y = torch.relu(self.c1(F.pad(x, (4, 0))))
        y = torch.relu(self.c2(F.pad(y, (2, 0)))) + y
        y = self.pool(F.pad(y, (1, 0), value=float("-inf")))                 # pad a max pool with -inf so the max is unaffected
        y, _ = self.gru(y.transpose(1, 2))
        return self.fc(y)

rc2 = streamize(CausalCRNN().eval(), torch.randn(1, 1, 256))
print(rc2.analysis.effective_stride, rc2.analysis.lookahead, rc2.analysis.receptive_field)
```

```
4 0.0 inf
```

The report now says `lookahead = 0` directly. The receptive field is `inf` because the GRU makes `a = −inf` (unbounded into the past), independently of the padding.

## 4. Exercises

**E1.** A model reports `lookahead = 6`, `S_out = 1`. You train it with labels shifted by `d = 5`. What is the latency, how many frames of future context does the model use, and which output frames have no label?

<details><summary>Answer</summary>

Latency `6 − 5 = 1` frame; future context 1 frame; the last `d = 5` output frames of every training sequence have no label (their targets would lie past the end) and must be masked. In streaming, those are among the frames `flush()` emits.
</details>

**E2.** In §3.1, why does only `j = 0` differ between `sym[j]` and `causal[j + 3]`, and what would differ if the first conv had no bias and no ReLU?

<details><summary>Answer</summary>

`c2` of the symmetric model reads its own zero padding at `j = 0` (position `−1` of `c1`'s output), while the causal model at index 3 reads `c1`'s real output for the same window, `relu(c1(0,0,0,x0,x1) + b1)`, which is `relu(b1 + w·x) ≠ 0`. Without bias and ReLU, `c1` applied to the zero-padded window is linear in `x`, still not zero, so the mismatch would remain unless the window were entirely padding; the two models agree exactly only in the interior. This is the ch06 §1.4 argument seen from the other side.
</details>

**E3.** Rewrite `Sym` so that `streamize` itself reports `lookahead = 0` and check that its receptive field is unchanged.

<details><summary>Answer</summary>

Replace `padding=2` by `F.pad(x, (4, 0))` before `c1` and `padding=1` by `F.pad(·, (2, 0))` before `c2` (the `Causal` class of §3.1), or use `ConstantPad1d((k−1, 0))` as `model_zoo/conv.py:9-24` does. Check it with the `r` (`Sym`) and `rc` (`Causal`) of §3.1; `effective_padding` is the output's `−a` (`report.py:128-134`):

```python
for res in (r, rc):
    print(res.analysis.effective_padding, res.analysis.lookahead, res.analysis.receptive_field)
```

```
3 3.0 7.0
6 0.0 7.0
```

`a` moved from `−3` to `−6`, `b` from `3` to `0`, `b − a + 1` is still 7.
</details>

**E4.** Demucs dns48 (ch16) has lookahead 763 samples. Its authors' `DemucsStreamer` reaches 41 ms latency by other means (a running normalisation and a shorter lookahead) at the cost of 7.7 dB SNR against the offline model. Sketch how label shifting would instead reduce its latency, and what it would cost.

<details><summary>Answer</summary>

Retrain (fine-tune) the same architecture with targets shifted by `d ≤ 763` samples (a multiple of the output stride, here 1); the exact streaming graph then delivers each enhanced sample `763 − d` samples after it arrives. Cost: the non-causal sinc resampling and valid convs no longer see `d` samples of future waveform, so enhancement quality moves towards that of a causal Demucs; nothing changes in `streamize`, whose report still says 763, to be read as `763 − d`.
</details>

## Next

[Appendix A — Formula cheat-sheet](appendix_a_formula_cheatsheet.md): every formula of the course on one page.
