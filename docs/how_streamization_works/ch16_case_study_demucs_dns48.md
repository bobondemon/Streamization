# Chapter 16 — Case study: pre-trained Demucs dns48

[← Table of contents](table_of_content.md) · 中文版：[ch16_case_study_demucs_dns48_zh.md](ch16_case_study_demucs_dns48_zh.md) · Next: [Chapter 17 — Case study: image backbones vs `google-research/receptive_field`](ch17_case_study_rf_backbones.md)

## Goal

* See the **adapter pattern** on a real model: which parts of a research `forward()` are utterance-level glue, and how each kind is moved out or rewritten so that the streamable core is left.
* Understand the sinc resampling rewrite — why zero-stuffing + interpolation *is* a stride-2 `ConvTranspose1d` with a fixed kernel, and decimation a stride-2 `Conv1d`.
* Know what `length_step` does for models that only accept lengths `L0 + k·P`.
* Read the reported numbers (min hop 16 ms, lookahead 47.7 ms, keeping 187 KiB, working 701 KiB, SNR 109 dB) and understand why the authors' hand-written streamer only reaches 7.7 dB against the same offline model.

Prerequisites: [ch05](ch05_fractional_rates_and_min_hop.md) (fractional rates, `min_hop`), [ch08](ch08_axis_tracking.md) (`length_step`), [ch10](ch10_analysis_rf_pass.md)–[ch11](ch11_analysis_counts_and_states.md) (CONVT / WINDOW rules, delay lines), [ch15](ch15_model_zoo_and_tests.md) (zoo entries and tests).

## 1. Concept

### 1.1 Adapters: separating the streamable core from utterance-level glue

`streamize()` accepts any `nn.Module`, but a research `forward()` almost always wraps the streamable network in code that needs the *whole* utterance. README "Streamizing your own backbone" lists the four kinds of glue and their fixes:

| glue in the original `forward` | why it cannot stream | fix |
|---|---|---|
| whole-signal statistics: `x / x.std()` | a reduction over time (rejected, ch18) | apply it **outside** the module; the caller passes the normalised signal and the scale |
| length-dependent padding / trim: `F.pad(x, (0, valid_length(L) − L))`, `x[..., :L]` | data-dependent slice bounds and pad amounts | use the model at **valid lengths** only, where both are identities, and drop them |
| resampling written with `stack` / strided views | `x[..., ::2]`-style strided time slices are rejected | rewrite as an equivalent `ConvTranspose1d` / `Conv1d` with a fixed kernel |
| `skip[..., :x.shape[-1]]` dynamic slices | dynamic time bound | plain `x + skip` once lengths are valid |

Demucs dns48 has all four. `DemucsStreamable` keeps the pre-trained encoder, LSTM and decoder modules *untouched* (they are referenced, not copied), replaces `upsample2` / `downsample2` by conv modules with a fixed kernel, and exposes `normalise()` as a helper for the caller. On valid lengths the adapter equals the original `Demucs.forward` to `1e-4` (`tests/test_pretrained_demucs_dns48.py:30`).

### 1.2 Sinc resampling as (transposed) convolution

`denoiser.resample.upsample2` interpolates a signal by 2: the even output samples are the original samples, the odd ones are a windowed-sinc interpolation of the neighbours (`zeros = 56` taps each side, a 112-tap kernel `w`). Zero-stuffing followed by an FIR is exactly a **transposed convolution with stride 2**: output `y[n]` receives `x[i]·wt[n − 2i + p]`. Choose the kernel length `K = 4·zeros − 1 = 223`, padding `p = 111` and put

* `wt[111] = 1.0` — for even outputs `y[2i]` the only non-zero tap hit is the centre, so `y[2i] = x[i]`;
* `wt[222 − 2k] = w[k]` — the even kernel taps hold the sinc in reverse; odd outputs `y[2i+1]` hit only those.

`output_padding = 1` makes the output length exactly `2L`. `downsample2` is the mirror image: a stride-2 `Conv1d` with the same `K = 223`, `p = 111`, centre tap `0.5` and even taps `0.5·w` — "even samples plus sinc-filtered odd samples, times 0.5". Both are verified against the `denoiser` originals to `~1e-6`.

Once they are convolutions, the analysis of ch10 applies: the upsampler is a CONVT with `k_eff = 223, s = 2, p = 111`, so `S' = S/2`, `a' = a + (111 − 223 + 1)/2·S = a − 111/2·S`, `b' = b + 111/2·S` — a symmetric window of ±55.5 input samples. That symmetric sinc is the **only** source of lookahead in the whole model; the causal encoder / decoder convs have no padding, and the LSTM is unidirectional.

### 1.3 Valid lengths and `length_step`

The encoder's five `Conv1d(k=8, s=4)` layers without padding consume their input exactly only when the (4× upsampled) length is `85 + 256k`-compatible; the original `forward` pads to `valid_length(L)` and trims the output back. The adapter drops both, so it must be *called* at valid lengths `L = 85 + 256·k` (`valid_length(80000) = 80213`, `valid_length(800) = 853`).

This matters for stage 1 of the pipeline (ch08): axis tracking runs the model at `L` and at a second length. The default second length is `2L`, which is **not** valid here (`2·853 = 1706 ≠ 85 + 256k`). `axis.py:135` therefore tries a list of steps: the given `length_step` if any, else `L` and then the smooth numbers `2^a 3^b 5^c` in increasing order, and warns when it had to search. Passing `length_step=256` skips the search.

### 1.4 What the offline model's lookahead means for latency

Lookahead is a property of the *offline* model (`b` of the output node, ch06): the output sample `j` depends on input up to `j + 763.25`. Any exact streamer must therefore wait for 763 future samples (47.7 ms at 16 kHz); with the minimal hop of 256 samples the algorithmic latency is `lookahead + hop = 63.7 ms`. The authors' `DemucsStreamer` reports 41.3 ms total — it is *not* exact: it truncates the sinc lookahead to 64 samples and normalises with a running estimate of the std instead of the utterance std, which is why it only reaches 7.7 dB SNR against the offline model while the streamized adapter reaches 109 dB.

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| the three pieces of glue and their fixes | `model_zoo/pretrained_demucs.py:3-13` (docstring) | normalisation outside, valid lengths, sinc → conv |
| valid lengths | `model_zoo/pretrained_demucs.py:22-29` `DNS48_PERIOD = 256`, `DNS48_VALID_OFFSET = 85`, `valid_length` | `85 + 256k` |
| sinc kernel | `model_zoo/pretrained_demucs.py:32-41` `_sinc`, `_sinc_kernel` | Hann window of `4·zeros + 1`, odd taps × sinc → 112 taps |
| upsample as ConvT | `model_zoo/pretrained_demucs.py:44-61` `SincUpsample2` | `K = 223`, centre tap 1.0, `padding=111`, `output_padding=1` |
| downsample as Conv | `model_zoo/pretrained_demucs.py:64-81` `SincDownsample2` | stride 2, `×0.5` |
| the adapter | `model_zoo/pretrained_demucs.py:84-114` `DemucsStreamable` | reuses `encoder / decoder / lstm`, skips as plain `+` |
| normalisation helper | `model_zoo/pretrained_demucs.py:117-119` `normalise` | `x / (floor + std)`, returns `std` |
| loading + guard | `model_zoo/pretrained_demucs.py:122-131` `load_dns48` | raises `ZooUnavailable` when `denoiser` / weights are missing |
| zoo entry | `model_zoo/pretrained_demucs.py:134-137` | `hops=[256, 512, 257, 853]`, `length_step=256` |
| second-length search | `streamization/axis.py:128-158` `_propagate_all` | `steps = [length_step] if length_step else [L] + smooth numbers`; warning at `:145` |
| the example | `examples/demucs_dns48.py:63-156` `main` | clip → pad → normalise → streamize → 16 ms chunks → SNR → `DemucsStreamer` |
| tests | `tests/test_pretrained_demucs_dns48.py:14`, `:30`, `:42` | resample equality, adapter == original, streams exactly |
| README adapter recipe | `README.md:231-244` "Streamizing your own backbone" | the four kinds of glue |

The docstring states the plan:

```python
# model_zoo/pretrained_demucs.py:3-10
The original `Demucs.forward` has three pieces that cannot be streamed as written:
  * utterance-level normalisation (`std` over the whole signal) -> done outside by the caller;
  * `F.pad(x, (0, valid_length(L) - L))` + `x[..., :L]`             -> the model is used at valid lengths only
    (L = 85 + 256 k for dns48), so both are identities and are dropped;
  * sinc resampling `upsample2` / `downsample2` written with `stack` / strided views -> rewritten as an exactly
    equivalent ConvTranspose1d / Conv1d with a fixed kernel (verified to ~1e-6 in tests/test_pretrained_demucs_dns48.py).
Everything else (encoder convs + GLU, unidirectional LSTM, decoder transposed convs, skip connections) is reused
from the pre-trained module unchanged, so `DemucsStreamable` == the original model on valid-length inputs.
```

The upsampler's kernel layout:

```python
# model_zoo/pretrained_demucs.py:47-58
def __init__(self, zeros: int = 56):
    super().__init__()
    w = _sinc_kernel(zeros)
    K = 4 * zeros - 1
    wt = torch.zeros(K)
    wt[2 * zeros - 1] = 1.0                       # the original samples pass through
    for k in range(2 * zeros):
        wt[2 * (2 * zeros - 1) - 2 * k] = w[k]    # interpolated samples in between
    self.conv = nn.ConvTranspose1d(1, 1, K, stride=2, padding=2 * zeros - 1, output_padding=1, bias=False)
    with torch.no_grad():
        self.conv.weight.copy_(wt.view(1, 1, K))
    self.conv.weight.requires_grad_(False)
```

The adapter's `forward` is the original one minus the glue — note the skip connections are plain additions:

```python
# model_zoo/pretrained_demucs.py:99-119
def forward(self, x):
    for up in self.up:
        x = up(x)
    skips = []
    for encode in self.encoder:
        x = encode(x)
        skips.append(x)
    x = x.permute(2, 0, 1)
    x, _ = self.lstm(x)
    x = x.permute(1, 2, 0)
    for decode in self.decoder:
        x = x + skips.pop(-1)
        x = decode(x)
    for down in self.down:
        x = down(x)
    return x

# helpers mirroring the original forward's normalisation
def normalise(self, x):
    std = x.mean(dim=1, keepdim=True).std(dim=-1, keepdim=True)
    return x / (self.floor + std), std
```

The zoo entry pins the hops (the model is slow) and the period:

```python
# model_zoo/pretrained_demucs.py:134-137
@register("demucs_dns48_pretrained", lambda: torch.randn(1, 1, valid_length(800)), tags={"pretrained", "speech", "convt", "rnn"},
          hops=[DNS48_PERIOD, 2 * DNS48_PERIOD, DNS48_PERIOD + 1, valid_length(800)], length_step=DNS48_PERIOD)
def demucs_dns48_pretrained():
    return load_dns48()
```

And the second-length search that `length_step` short-circuits:

```python
# streamization/axis.py:135-147
steps = [length_step] if length_step else [L] + [d for d in _candidate_steps() if d != L]
first_err = None
for d in steps:
    try:
        _Prop(gm, "sequence length changes").propagate(_extend(x, t, d), *args[1:])
        break
    except AxisTrackingError as e:
        first_err = first_err or e
else:
    raise first_err
if length_step is None and d != L:
    warnings.warn(f"the model only runs for some sequence lengths; used L+{d} for the time-axis analysis "
                  f"(pass length_step={d} to streamize() to skip the search)")
```

## 3. Worked example

### 3.1 The resamplers, checked in isolation

`denoiser` is installed in this `.venv` and the weights are cached (the first run downloads 71 MB), so the pieces can be run directly. The snippets below run in order in one Python session (from the repo root); the example script itself is not re-run here, so that `examples/output/demucs_dns48/report.txt` is not overwritten:

```python
import torch, torch.nn as nn
from model_zoo.pretrained_demucs import valid_length, _sinc_kernel, SincUpsample2, SincDownsample2
from denoiser.resample import upsample2, downsample2
from streamization import streamize
print("valid_length:", [(n, valid_length(n)) for n in (1, 85, 86, 800, 80000)])
w = _sinc_kernel(); up, down = SincUpsample2(), SincDownsample2()
print("sinc kernel taps:", len(w), "| K =", up.conv.kernel_size[0])
wt = up.conv.weight.view(-1); odd = wt[1::2].clone(); odd[55] = 0.0
print("up kernel: centre tap wt[111] =", wt[111].item(), "| other odd taps all zero:", bool((odd == 0).all()),
      "| even taps == time-reversed sinc:", bool(torch.equal(wt[0::2], w.flip(0))))
wc = down.conv.weight.view(-1)
print("down kernel: wc[111] =", wc[111].item(), "| even taps == 0.5*sinc:", bool(torch.equal(wc[0::2], 0.5 * w)))
torch.manual_seed(0); x = torch.randn(2, 1, 1000)
print("SincUpsample2 vs denoiser.upsample2 max|diff| =", f"{(up(x) - upsample2(x)).abs().max().item():.2e}")
print("SincDownsample2 vs denoiser.downsample2 max|diff| =", f"{(down(x) - downsample2(x)).abs().max().item():.2e}")
for name, mod in (("SincUpsample2", up), ("SincDownsample2", down)):
    r = streamize(nn.Sequential(mod).eval(), torch.randn(1, 1, 64))
    i = r.analysis.analysis.output_infos[0]
    print(f"{name} alone: S = {i.S} a = {i.a} b = {i.b} rf = {i.rf} min_hop = {r.min_hop}")
```

`odd[55]` is `wt[111]` (the 55th odd tap); it is zeroed first so that the check can confirm that the *other* odd taps are all zero.

```
valid_length: [(1, 85), (85, 85), (86, 341), (800, 853), (80000, 80213)]
sinc kernel taps: 112 | K = 223
up kernel: centre tap wt[111] = 1.0 | other odd taps all zero: True | even taps == time-reversed sinc: True
down kernel: wc[111] = 0.5 | even taps == 0.5*sinc: True
SincUpsample2 vs denoiser.upsample2 max|diff| = 1.67e-06
SincDownsample2 vs denoiser.downsample2 max|diff| = 8.94e-07
SincUpsample2 alone: S = 1/2 a = -111/2 b = 111/2 rf = 112.0 min_hop = 1
SincDownsample2 alone: S = 2 a = -111 b = 111 rf = 223.0 min_hop = 2
```

The `S, a, b` are ch10's CONVT rule with `k_eff = 223, s = 2, p = 111` applied to the placeholder (`S = 1, a = b = 0`): `S' = 1/2`, `a' = (111 − 223 + 1)/2 = −111/2`, `b' = 111/2`.

### 3.2 Reading the saved report

`examples/output/demucs_dns48/report.txt` (lines 6-9, 30, 56-58) — the head and tail of the per-node table (the separator line and the last `live_bytes` column omitted):

```
node         kind      k   s pl  pr  S   rate  a      b      rf     lookahead in/call out/call state_frames keeping_bytes
x            pointwise -   - -   -   1   1     0      0      1      0         256     256      0            0
up_0_conv    convt     223 2 111 -   1/2 2     -111/2 111/2  112    55.5      256     512      221          884
up_1_conv    convt     223 2 111 -   1/4 4     -333/4 333/4  167.5  83.25     512     1024     221          884
encoder_0_0  window    8   4 0   0   1   1     -333/4 85     169.25 85        1024    256      7            28
...
lstm_lstm    rnn       -   - -   -   256 1/256 -inf   680    inf    680       1       1        fixed        12288
...
decoder_4_2  convt     8   4 0   -   1/4 4     -inf   680    inf    680       256     1024     4            16
down_0_conv  window    223 2 111 111 1/2 2     -inf   2831/4 inf    707.75    1024    512      221          884
down_1_conv  window    223 2 111 111 1   1     -inf   3053/4 inf    763.25    512     256      222          888
```

Follow `b` (the lookahead) through the graph with the ch10 rules:

* `up_1_conv`: CONVT on `S = 1/2`: `b = 111/2 + 111/2·(1/2) = 333/4`; `S = 1/4`.
* `encoder_0_0`: WINDOW `k = 8, s = 4, pl = 0` on `S = 1/4`: `b = 333/4 + 7·(1/4) = 85`; `S = 1`. Each further encoder layer adds `7·S`: `85 + 7 = 92`, `92 + 28 = 120`, `120 + 112 = 232`, `232 + 448 = 680`.
* `lstm_lstm`: `a = −inf` (receptive field unbounded into the past), `b` unchanged. The reported buffers below stay exact all the same: what a state has to hold follows `b`, which the LSTM leaves finite, not `a`.
* decoder `ConvTranspose1d(k=8, s=4, p=0)`: `b' = b + 0 = 680` for all of them (CONVT adds `p/s·S = 0`).
* `down_0_conv`: WINDOW `k = 223, s = 2, pl = 111` on `S = 1/4`: `b = 680 + (222 − 111)·(1/4) = 707.75`.
* `down_1_conv`: on `S = 1/2`: `b = 707.75 + 111·(1/2) = 763.25` — the model's lookahead.

`min hop = 256` is the lcm of the numerators of every `S` in the table (`1, 1/2, 1/4, 1, 4, 16, 64, 256, ...`). The summary lines (report lines 60-62, 71-75):

```
min hop = 256 frames, hop = 256; S_out = 1; receptive field = inf input frames; lookahead = 763.25 input frames
keeping buffer = 191360 bytes (steady), 256094 bytes (max during warm-up)
working buffer = 717760 bytes (peak at node 'cat_23')

min hop            = 256 samples = 16.0 ms
lookahead          = 763 samples = 47.70 ms  (algorithmic latency = lookahead + hop = 63.7 ms at the minimal hop)
receptive field    = inf (LSTM: unbounded past)
keeping buffer     = 186.9 KiB steady, 250.1 KiB max (32 state tensors)
working buffer     = 700.9 KiB (peak at 'cat_23')
```

The keeping buffer is dominated by the U-Net skip connections (report lines 64-69):

```
  add:   permute_1 [-inf, 680] centre=- delay=0 | encoder_0_7 [-333/4, 680] centre=2387/8 delay=0  -> aligned
  add_1: decoder_0_3 [-inf, 680] centre=- delay=0 | encoder_0_6 [-333/4, 232] centre=595/8 delay=5 (max 7)  -> aligned
  add_2: decoder_1_3 [-inf, 680] centre=- delay=0 | encoder_0_5 [-333/4, 120] centre=147/8 delay=25 (max 35)  -> aligned
  add_3: decoder_2_3 [-inf, 680] centre=- delay=0 | encoder_0_4 [-333/4, 92] centre=35/8 delay=105 (max 147)  -> aligned
  add_4: decoder_3_3 [-inf, 680] centre=- delay=0 | encoder_0_3 [-333/4, 85] centre=7/8 delay=427 (max 595)  -> aligned
```

Each encoder output is ready long before the matching decoder output (which waits for the whole encoder lookahead of 680 samples), so it is delayed: 5, 25, 105, 427 frames at its own rate — `add_4`'s 427 frames of a 48-channel float tensor are `427 × 48 × 4 = 81 984` bytes, the largest single state (table line 54). No branch is flagged `MISALIGNED`: the LSTM branch has no centre, so the criterion is vacuous, and the delays are pure lookahead bookkeeping, not asymmetric padding.

### 3.3 Streaming the clip and the official streamer

Redo the computations of `examples/demucs_dns48.py` with the same clip and the same weights, but without writing any file (the clip was downloaded into `examples/data/` the first time the example ran; this takes a dozen seconds or so):

```python
import math, warnings, numpy as np, soundfile as sf, torch.fx as fx
from model_zoo.pretrained_demucs import DNS48_PERIOD, load_dns48
from denoiser import pretrained
from denoiser.demucs import DemucsStreamer

def snr_db(ref, y):
    return 10 * math.log10(float((ref ** 2).sum()) / max(float(((ref - y) ** 2).sum()), 1e-20))

audio, sr = sf.read("examples/data/Lab41-SRI-VOiCES-rm1-babb-mc01-stu-clo.wav", dtype="float32")
L = valid_length(len(audio)); x = torch.from_numpy(np.pad(audio, (0, L - len(audio)))).view(1, 1, -1)
print("noisy clip:", len(audio), "samples at", sr, "Hz, padded to valid length", L)
orig = pretrained.dns48().eval()
with torch.no_grad():
    y_ref = orig(x)
model = load_dns48(); xn, std = model.normalise(x)
res = streamize(fx.symbolic_trace(model), xn, time_dim=-1, length_step=DNS48_PERIOD); rep = res.analysis
print("min hop =", res.min_hop, "| lookahead =", rep.lookahead, "| rf =", rep.receptive_field)
print(f"keeping = {rep.keeping_bytes} B steady ({rep.keeping_bytes / 1024:.1f} KiB), {rep.keeping_bytes_max} B max ({rep.keeping_bytes_max / 1024:.1f} KiB), {len(res.state_specs)} states")
print(f"working = {rep.working_bytes} B ({rep.working_bytes / 1024:.1f} KiB) at '{rep.working_peak_node}'")
run = res.runner(); outs = []
with torch.no_grad():
    for i in range(0, L, res.min_hop):
        outs.append(run.feed(xn[..., i:i + res.min_hop]))
    outs.append(run.flush())
y_stream = std * torch.cat(outs, -1)
print("per-call frames[:5] =", [o.shape[-1] for o in outs[:5]])
print(f"stream vs offline: max|diff| = {(y_stream - y_ref).abs().max().item():.2e}, SNR = {snr_db(y_ref, y_stream):.1f} dB")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    r2 = streamize(fx.symbolic_trace(model), xn, time_dim=-1)
print("without length_step:", [str(m.message) for m in caught if "length" in str(m.message)], "| min_hop", r2.min_hop)
streamer = DemucsStreamer(orig, dry=0, num_frames=1)
print(f"official DemucsStreamer: frame_length={streamer.frame_length}, total_length={streamer.total_length}, resample_lookahead={streamer.resample_lookahead}, stride={streamer.stride}")
with torch.no_grad():
    pieces = [streamer.feed(x[0, :, i:i + streamer.frame_length]) for i in range(0, L, streamer.frame_length)]
    pieces.append(streamer.flush())
y_off = torch.cat(pieces, -1)[None]; n = min(y_off.shape[-1], y_ref.shape[-1])
print(f"official vs offline SNR = {snr_db(y_ref[..., :n], y_off[..., :n]):.1f} dB")
```

```
noisy clip: 80000 samples at 16000 Hz, padded to valid length 80213
min hop = 256 | lookahead = 763.25 | rf = inf
keeping = 191360 B steady (186.9 KiB), 256094 B max (250.1 KiB), 32 states
working = 717760 B (700.9 KiB) at 'cat_23'
per-call frames[:5] = [0, 0, 173, 256, 256]
stream vs offline: max|diff| = 7.02e-08, SNR = 109.2 dB
without length_step: ['the model only runs for some sequence lengths; used L+256 for the time-axis analysis (pass length_step=256 to streamize() to skip the search)'] | min_hop 256
official DemucsStreamer: frame_length=597, total_length=661, resample_lookahead=64, stride=256
official vs offline SNR = 7.7 dB
```

`y_ref` is the original `Demucs.forward` (normalisation included); what is streamed is the adapter, fed the normalised `xn`, with the output multiplied back by `std`.

* The first two 256-sample calls emit nothing (512 < 763.25); the third has seen 768 samples and emits 173 frames — the per-node FIFO simulation of ch11, not the closed form of ch06 §1.2 (that only holds for a plain window chain). From then on it is 256 per call.
* `7.02e-08` / `109.2 dB` reproduces the saved report exactly (report lines 77-79).
* Without `length_step`, the smooth-number search lands on `256` and warns (`axis.py:146`) — same result, one warning and a few extra `ShapeProp` runs.
* The official streamer works on 597-sample frames (37.3 ms) with a 64-sample resample lookahead (41.3 ms total), i.e. it *approximates* the sinc and normalises with a running std; measured against the same offline output it reaches only 7.7 dB. Our stream is exact because the normalisation is applied outside the graph on the same `std` the offline model used — which is the honest caveat: a deployment must choose a *causal* normalisation, and the adapter shows exactly where that choice lives (`normalise`, one line).

### 3.4 The three tests

`tests/test_pretrained_demucs_dns48.py` is skipped as a whole when `denoiser` is not importable (`:11` `importorskip`) and per test when the weights cannot be loaded (`:23-27`, `ZooUnavailable` → `pytest.skip`):

1. `test_conv_resample_matches_denoiser` (`:12`) — `SincUpsample2` / `SincDownsample2` equal `upsample2` / `downsample2` at `atol=1e-5`.
2. `test_adapter_equals_original_forward` (`:28`) — `std · adapter(normalise(x))` equals `Demucs.forward(x)` at `atol=1e-4` on `valid_length(3000) = 3157` samples.
3. `test_dns48_streams_exactly` (`:40`) — `assert_streams_equal` with `hops=[256, 768, L]`, `length_step=256`, one random chunking, `atol=1e-4`; asserts `min_hop == 256`.

## 4. Exercises

**E1.** Derive `a` and `b` of `up_1_conv` from those of `up_0_conv` with the CONVT rule, then `b` of `encoder_0_0`.

<details><summary>Answer</summary>

`up_0_conv` has `S = 1/2, a = −111/2, b = 111/2`. CONVT with `k_eff = 223, s = 2, p = 111`: `S' = 1/4`, `a' = −111/2 + (111 − 223 + 1)/2 · (1/2) = −111/2 − 111/4 = −333/4`, `b' = 111/2 + (111/2)·(1/2) = 333/4`. Then WINDOW `k = 8, s = 4, pl = 0` on `S = 1/4`: `b = 333/4 + (8 − 1 − 0)·(1/4) = 340/4 = 85`, `a` unchanged, `S = 1`. Matches report lines 8-9.
</details>

**E2.** What happens if you put `x = x / (self.floor + x.mean(1, keepdim=True).std(-1, keepdim=True))` *inside* `DemucsStreamable.forward`? Which node is named in the error, and which zoo model shows the same rejection?

<details><summary>Answer</summary>

`std(dim=-1)` is a reduction over the time axis: `_dim_op` (`registry/handlers/pointwise.py:50-51`) raises `UnsupportedOpError("std", "operates along the time axis (not streamable)")`. It is the same rejection as `bad_mean_over_time` in `model_zoo/unsupported.py:23` (ch18). This is exactly why normalisation is a *caller* responsibility in the adapter. You do not need to load dns48 to see the same error; a tiny module that does only this normalisation is enough:

```python
class Norm(nn.Module):
    def forward(self, x):
        return x / (1e-3 + x.mean(1, keepdim=True).std(-1, keepdim=True))

from streamization.errors import UnsupportedOpError
try:
    streamize(Norm(), torch.randn(1, 1, 853))
except UnsupportedOpError as e:
    print("UnsupportedOpError:", e)
```

```
UnsupportedOpError: node 'std': operates along the time axis (not streamable)
```

`x.mean(1, …)` averages over the channels and is fine; what is rejected is the `std` along time that follows.
</details>

**E3.** The example streams at `hop = 256`. What would `hop = 512` change in the report, and what does `hop = 300` do?

<details><summary>Answer</summary>

`hop = 512` is a multiple of `min_hop`, so every per-call shape is still constant after warm-up; `in/call` and `out/call` double, the algorithmic latency becomes `763 + 512` samples, the steady keeping buffer is unchanged (state sizes depend on `T` only through the steady-state theorem), the working buffer grows. `hop = 300` is not a multiple: `analyze` warns (`analysis.py:415-415`), the result is still exact, but shapes vary with period `lcm(300, 256)/300` calls and the report's steady numbers are taken at `T_max`, a multiple of `hop`.
</details>

**E4.** Check `add_4`'s keeping bytes: 427 frames of the `encoder_0_3` output. What is the channel count, and why does the max during warm-up (595 frames) exceed the steady value?

<details><summary>Answer</summary>

`81 984 / (427 × 4) = 48` channels (dns48's first hidden width). During warm-up the decoder branch emits nothing until the whole 680-sample encoder lookahead has arrived, while the encoder branch keeps producing, so the surplus peaks at 595 frames and then settles to 427 once both sides advance by 256 frames per call — ch11's `sync` state with `max_frames > steady_frames`.
</details>

## Next

[Chapter 17 — Case study: image backbones vs `google-research/receptive_field`](ch17_case_study_rf_backbones.md): the external check of the receptive-field arithmetic on eight TF-slim backbones, and the two `SAME` conventions.
