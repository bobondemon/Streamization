# 第 16 章 — 案例：pre-trained Demucs dns48

[← 回大綱](table_of_content_zh.md) · English: [ch16_case_study_demucs_dns48.md](ch16_case_study_demucs_dns48.md) · 下一章：[第 17 章 — 案例：影像 backbone 對照 `google-research/receptive_field`](ch17_case_study_rf_backbones_zh.md)

## 目標

* 在真實模型上看 **adapter（轉接器）模式**：研究用 `forward()` 裡哪些部分是 utterance-level 的黏合碼（glue），
  以及每一種要怎麼搬出去或改寫，讓可串流的核心留下來。
* 理解 sinc 重取樣的改寫 —— 為什麼 zero-stuffing + interpolation *就是* 一個固定 kernel 的 stride-2
  `ConvTranspose1d`，而 decimation 是 stride-2 的 `Conv1d`。
* 知道 `length_step` 對「只接受 `L0 + k·P` 長度」的模型做了什麼。
* 讀懂報表數字（min hop 16 ms、lookahead 47.7 ms、keeping 187 KiB、working 701 KiB、SNR 109 dB），
  並理解為什麼作者手寫的 streamer 對同一個 offline 模型只有 7.7 dB。

先備知識：第 5 章（分數 rate、`min_hop`）、第 8 章（`length_step`）、第 10–11 章（CONVT / WINDOW 規則、delay line）、第 15 章。

## 1. 觀念

### 1.1 Adapter：把可串流的核心從 utterance-level 黏合碼分離出來

`streamize()` 接受任何 `nn.Module`，但研究用的 `forward()` 幾乎總是把可串流的網路包在需要*整段* utterance 的程式碼裡。
README「Streamizing your own backbone」列出四種黏合碼與對應的修法：

| 原始 `forward` 裡的黏合碼 | 為什麼無法串流 | 修法 |
|---|---|---|
| 全訊號統計量：`x / x.std()` | 沿時間的 reduction（被拒絕，第 18 章） | 在 module **外面**做；呼叫端傳入正規化後的訊號與 scale |
| 隨長度變的 padding / trim：`F.pad(x, (0, valid_length(L) − L))`、`x[..., :L]` | 資料相關的 slice 邊界與 pad 量 | 只在 **valid length** 使用模型，此時兩者都是 identity，直接刪掉 |
| 用 `stack` / strided view 寫的重取樣 | `x[..., ::2]` 這類 strided 時間切片被拒絕 | 改寫成等價的固定 kernel `ConvTranspose1d` / `Conv1d` |
| `skip[..., :x.shape[-1]]` 動態切片 | 動態時間邊界 | 長度合法後直接 `x + skip` |

Demucs dns48 四種都有。`DemucsStreamable` 把 pre-trained 的 encoder、LSTM、decoder module *原封不動*留著
（是引用，不是複製），把 `upsample2` / `downsample2` 換成固定 kernel 的 conv module，並把 `normalise()` 提供給
呼叫端當 helper。在 valid length 上，adapter 與原始 `Demucs.forward` 相等到 `1e-4`（`tests/test_pretrained_demucs_dns48.py:28`）。

### 1.2 把 sinc 重取樣寫成（transposed）convolution

`denoiser.resample.upsample2` 把訊號內插 2 倍：偶數輸出樣本是原始樣本，奇數樣本是鄰居的 windowed-sinc 內插
（每側 `zeros = 56` 個 tap，112-tap 的 kernel `w`）。Zero-stuffing 再接 FIR 正好就是 **stride 2 的 transposed
convolution**：輸出 `y[n]` 收到 `x[i]·wt[n − 2i + p]`。取 kernel 長度 `K = 4·zeros − 1 = 223`、padding `p = 111`，並令

* `wt[111] = 1.0` —— 偶數輸出 `y[2i]` 唯一碰到的非零 tap 是中心，所以 `y[2i] = x[i]`；
* `wt[222 − 2k] = w[k]` —— 偶數 kernel tap 放反轉的 sinc；奇數輸出 `y[2i+1]` 只會碰到這些。

`output_padding = 1` 讓輸出長度恰好是 `2L`。`downsample2` 是鏡像：同樣 `K = 223`、`p = 111` 的 stride-2 `Conv1d`，
中心 tap `0.5`、偶數 tap `0.5·w` —— 「偶數樣本加上 sinc 濾波後的奇數樣本，乘 0.5」。兩者都與 `denoiser` 原版
驗證到 `~1e-6`。

一旦變成 convolution，第 10 章的分析就適用：upsampler 是 `k_eff = 223, s = 2, p = 111` 的 CONVT，所以 `S' = S/2`、
`a' = a + (111 − 223 + 1)/2·S = a − 111/2·S`、`b' = b + 111/2·S` —— 一個 ±55.5 個輸入樣本的對稱視窗。這個對稱
sinc 是整個模型 **唯一** 的 lookahead 來源；因果的 encoder / decoder conv 沒有 padding，LSTM 是單向的。

### 1.3 Valid length 與 `length_step`

Encoder 的五層無 padding `Conv1d(k=8, s=4)` 只有在（4 倍上取樣後的）長度符合 `85 + 256k` 時才會剛好吃完輸入；
原始 `forward` 先 pad 到 `valid_length(L)` 再把輸出 trim 回去。Adapter 把兩者都刪了，所以必須在 valid length
`L = 85 + 256·k` 下*呼叫*（`valid_length(80000) = 80213`、`valid_length(800) = 853`）。

這對 pipeline 的第 1 階段（第 8 章）很重要：軸追蹤會在 `L` 與第二個長度各跑一次模型。預設的第二長度是 `2L`，
在這裡**不**合法（`2·853 = 1706 ≠ 85 + 256k`）。因此 `axis.py:136` 會嘗試一串步長：有給 `length_step` 就用它，
否則先 `L`，再依序試 smooth number `2^a 3^b 5^c`，而且搜尋過就會警告。傳 `length_step=256` 可以跳過搜尋。

### 1.4 Offline 模型的 lookahead 對 latency 的意義

Lookahead 是 *offline* 模型的性質（輸出 node 的 `b`，第 6 章）：輸出樣本 `j` 依賴輸入直到 `j + 763.25`。
任何精確的 streamer 都必須等 763 個未來樣本（16 kHz 下 47.7 ms）；以最小 hop 256 樣本計，演算法 latency 是
`lookahead + hop = 63.7 ms`。作者的 `DemucsStreamer` 報 41.3 ms 總延遲 —— 它*不是*精確的：它把 sinc 的 lookahead
截到 64 個樣本，並用 std 的 running 估計而不是 utterance std 做正規化，這就是它對 offline 模型只有 7.7 dB SNR、
而 streamize 後的 adapter 有 109 dB 的原因。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 三種黏合碼與修法 | `model_zoo/pretrained_demucs.py:3-13`（docstring） | 正規化移到外面、valid length、sinc → conv |
| valid length | `model_zoo/pretrained_demucs.py:22-29` `DNS48_PERIOD = 256`、`DNS48_VALID_OFFSET = 85`、`valid_length` | `85 + 256k` |
| sinc kernel | `model_zoo/pretrained_demucs.py:32-41` `_sinc`、`_sinc_kernel` | `4·zeros + 1` 的 Hann window，奇數 tap × sinc → 112 tap |
| upsample 寫成 ConvT | `model_zoo/pretrained_demucs.py:44-61` `SincUpsample2` | `K = 223`、中心 tap 1.0、`padding=111`、`output_padding=1` |
| downsample 寫成 Conv | `model_zoo/pretrained_demucs.py:64-81` `SincDownsample2` | stride 2、`×0.5` |
| adapter | `model_zoo/pretrained_demucs.py:84-114` `DemucsStreamable` | 重用 `encoder / decoder / lstm`，skip 直接 `+` |
| 正規化 helper | `model_zoo/pretrained_demucs.py:117-119` `normalise` | `x / (floor + std)`，回傳 `std` |
| 載入 + 保護 | `model_zoo/pretrained_demucs.py:122-131` `load_dns48` | 缺 `denoiser` / 權重時丟 `ZooUnavailable` |
| zoo entry | `model_zoo/pretrained_demucs.py:134-137` | `hops=[256, 512, 257, 853]`、`length_step=256` |
| 第二長度搜尋 | `streamization/axis.py:129-149` `_propagate_all` | `steps = [length_step] if length_step else [L] + smooth numbers`；警告在 `:147` |
| 範例 | `examples/demucs_dns48.py:63-156` `main` | 音檔 → pad → normalise → streamize → 16 ms chunk → SNR → `DemucsStreamer` |
| 測試 | `tests/test_pretrained_demucs_dns48.py:12`、`:28`、`:40` | 重取樣相等、adapter == 原版、串流精確 |
| README 的 adapter 食譜 | `README.md:135-148` "Streamizing your own backbone" | 四種黏合碼 |

Docstring 說明了計畫：

```python
# model_zoo/pretrained_demucs.py:3-10
The original `Demucs.forward` has three pieces that cannot be streamed as written:
  * utterance-level normalisation (`std` over the whole signal) -> done outside by the caller;
  * `F.pad(x, (0, valid_length(L) - L))` + `x[..., :L]`             -> the model is used at valid lengths only
    (L = 85 + 256 k for dns48), so both are identities and are dropped;
  * sinc resampling `upsample2` / `downsample2` written with `stack` / strided views -> rewritten as an exactly
    equivalent ConvTranspose1d / Conv1d with a fixed kernel (verified to ~1e-6 in tests/test_pretrained.py).
Everything else (encoder convs + GLU, unidirectional LSTM, decoder transposed convs, skip connections) is reused
from the pre-trained module unchanged, so `DemucsStreamable` == the original model on valid-length inputs.
```

Upsampler 的 kernel 排法：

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

Adapter 的 `forward` 就是原版減掉黏合碼 —— 注意 skip connection 是單純的加法：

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

Zoo entry 固定了 hop（模型很慢）與週期：

```python
# model_zoo/pretrained_demucs.py:134-137
@register("demucs_dns48_pretrained", lambda: torch.randn(1, 1, valid_length(800)), tags={"pretrained", "speech", "convt", "rnn"},
          hops=[DNS48_PERIOD, 2 * DNS48_PERIOD, DNS48_PERIOD + 1, valid_length(800)], length_step=DNS48_PERIOD)
def demucs_dns48_pretrained():
    return load_dns48()
```

以及 `length_step` 可以短路掉的第二長度搜尋：

```python
# streamization/axis.py:136-148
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

## 3. 手算範例

### 3.1 單獨檢查重取樣器

這個 `.venv` 裝了 `denoiser`，權重與音檔也已快取，所以各個零件可以直接跑（scratchpad 腳本；範例腳本本身**沒有**重跑，
以免動到 `examples/output/demucs_dns48/report.txt`）：

```python
from model_zoo.pretrained_demucs import valid_length, _sinc_kernel, SincUpsample2, SincDownsample2
from denoiser.resample import upsample2, downsample2
from streamization import streamize
print([(n, valid_length(n)) for n in (1, 85, 86, 800, 80000)])
w = _sinc_kernel(); up, down = SincUpsample2(), SincDownsample2()
wt = up.conv.weight.view(-1); odd = wt[1::2].clone(); odd[55] = 0.0
print("centre tap wt[111] =", wt[111].item(), "| other odd taps zero:", bool((odd == 0).all()),
      "| even taps == reversed sinc:", bool(torch.equal(wt[0::2], w.flip(0))))
x = torch.randn(2, 1, 1000)
print("up   vs denoiser:", f"{(up(x) - upsample2(x)).abs().max().item():.2e}")
print("down vs denoiser:", f"{(down(x) - downsample2(x)).abs().max().item():.2e}")
i = streamize(nn.Sequential(up).eval(), torch.randn(1, 1, 64)).analysis.analysis.output_infos[0]
print("SincUpsample2 alone: S =", i.S, "a =", i.a, "b =", i.b, "rf =", i.rf)
```

```
valid_length: [(1, 85), (85, 85), (86, 341), (800, 853), (80000, 80213)]
sinc kernel taps: 112 | K = 4*56-1 = 223
up kernel: centre tap wt[111] = 1.0 | other odd taps all zero: True | even taps == time-reversed sinc: True
down kernel: wc[111] = 0.5 | even taps == 0.5*sinc: True
SincUpsample2 vs denoiser.upsample2 max|diff| = 1.67e-06
SincDownsample2 vs denoiser.downsample2 max|diff| = 8.94e-07
SincUpsample2 alone: S = 1/2 a = -111/2 b = 111/2 rf = 112.0 min_hop = 1
SincDownsample2 alone: S = 2 a = -111 b = 111 rf = 223.0 min_hop = 2
```

這組 `S, a, b` 是第 10 章的 CONVT 規則以 `k_eff = 223, s = 2, p = 111` 套在 placeholder（`S = 1, a = b = 0`）上：
`S' = 1/2`、`a' = (111 − 223 + 1)/2 = −111/2`、`b' = 111/2`。

### 3.2 讀存檔的報表

`examples/output/demucs_dns48/report.txt`（第 6-9、30、56-58 行）—— 每個 node 一列的表格頭尾：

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

用第 10 章的規則沿著 graph 追 `b`（lookahead）：

* `up_1_conv`：`S = 1/2` 上的 CONVT：`b = 111/2 + 111/2·(1/2) = 333/4`；`S = 1/4`。
* `encoder_0_0`：`S = 1/4` 上的 WINDOW `k = 8, s = 4, pl = 0`：`b = 333/4 + 7·(1/4) = 85`；`S = 1`。
  之後每層 encoder 加 `7·S`：`85 + 7 = 92`、`92 + 28 = 120`、`120 + 112 = 232`、`232 + 448 = 680`。
* `lstm_lstm`：`a = −inf`（receptive field 往過去無界），`b` 不變。下面回報的 buffer 仍然精確：state 需要持有多少
  取決於 LSTM 之後仍然有限的 `b`，而非 `a`。
* decoder 的 `ConvTranspose1d(k=8, s=4, p=0)`：每一個都 `b' = b + 0 = 680`（CONVT 加的是 `p/s·S = 0`）。
* `down_0_conv`：`S = 1/4` 上的 WINDOW `k = 223, s = 2, pl = 111`：`b = 680 + (222 − 111)·(1/4) = 707.75`。
* `down_1_conv`：`S = 1/2` 上：`b = 707.75 + 111·(1/2) = 763.25` —— 模型的 lookahead。

`min hop = 256` 是表中所有 `S` 分子的 lcm（`1, 1/2, 1/4, 1, 4, 16, 64, 256, ...`）。摘要行（報表第 60-62、71-75 行）：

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

Keeping buffer 主要來自 U-Net 的 skip connection（報表第 64-69 行）：

```
  add:   permute_1 [-inf, 680] centre=- delay=0 | encoder_0_7 [-333/4, 680] centre=2387/8 delay=0  -> aligned
  add_1: decoder_0_3 [-inf, 680] centre=- delay=0 | encoder_0_6 [-333/4, 232] centre=595/8 delay=5 (max 7)  -> aligned
  add_2: decoder_1_3 [-inf, 680] centre=- delay=0 | encoder_0_5 [-333/4, 120] centre=147/8 delay=25 (max 35)  -> aligned
  add_3: decoder_2_3 [-inf, 680] centre=- delay=0 | encoder_0_4 [-333/4, 92] centre=35/8 delay=105 (max 147)  -> aligned
  add_4: decoder_3_3 [-inf, 680] centre=- delay=0 | encoder_0_3 [-333/4, 85] centre=7/8 delay=427 (max 595)  -> aligned
```

每個 encoder 輸出都遠早於對應的 decoder 輸出就緒（後者要等完整的 encoder lookahead 680 個樣本），所以被延遲：
以各自的 rate 計為 5、25、105、427 幀 —— `add_4` 的 427 幀 48-channel float tensor 是 `427 × 48 × 4 = 81 984`
bytes，最大的單一 state（表格第 53 行）。沒有任何分支被標 `MISALIGNED`：LSTM 分支沒有中心，判準自然成立，
而這些 delay 純粹是 lookahead 的記帳，不是不對稱的 padding。

### 3.3 串流音檔，以及官方 streamer

在 scratch 腳本裡重做範例的計算（同一段音檔、同一組權重、不寫任何檔案）得到：

```
noisy clip: 80000 samples, padded to valid length 80213
min hop = 256; lookahead = 763.25; rf = inf
keeping = 191360 B steady (186.9 KiB), 256094 B max (250.1 KiB), 32 states
working = 717760 B (700.9 KiB) at 'cat_23'
first output after 768 samples, 173 frames; then 256 per chunk; per-call frames[:5] = [0, 0, 173, 256, 256]
stream vs offline: max|diff| = 7.02e-08, SNR = 109.2 dB
without length_step: ['the model only runs for some sequence lengths; used L+256 for the time-axis analysis (pass length_step=256 to streamize() to skip the search)'] (min_hop 256)
official DemucsStreamer: frame_length=597, total_length=661, resample_lookahead=64, stride=256
official vs offline SNR = 7.7 dB
```

* 前兩次 256 樣本的呼叫什麼都不吐（512 < 763.25）；第三次已看到 768 個樣本，吐出 173 幀 —— 這是第 11 章的逐 node
  FIFO 模擬，不是第 15 章的閉式解（閉式解只對整數 stride 的鏈成立）。之後每次 256 幀。
* `7.02e-08` / `109.2 dB` 與存檔報表完全一致（報表第 77-79 行）。
* 不給 `length_step` 時，smooth-number 搜尋落在 `256` 並警告（`axis.py:147`）—— 結果相同，多一個警告和幾次
  `ShapeProp`。
* 官方 streamer 以 597 樣本的 frame（37.3 ms）工作，resample lookahead 64 樣本（總計 41.3 ms），也就是它*近似*了
  sinc，並用 running std 做正規化；對同一個 offline 輸出量測只有 7.7 dB。我們的串流之所以精確，是因為正規化在 graph
  外面、用的是 offline 模型同一個 `std` —— 這也是誠實的但書：實際部署必須選一個*因果的*正規化，而 adapter 正好指出
  這個選擇住在哪裡（`normalise`，一行）。

### 3.4 三個測試

`tests/test_pretrained_demucs_dns48.py` 在 `denoiser` 無法 import 時整個跳過（`:9` `importorskip`），權重載不到時
逐測試跳過（`:21-25`，`ZooUnavailable` → `pytest.skip`）：

1. `test_conv_resample_matches_denoiser`（`:12`）—— `SincUpsample2` / `SincDownsample2` 與 `upsample2` / `downsample2`
   在 `atol=1e-5` 下相等。
2. `test_adapter_equals_original_forward`（`:28`）—— `std · adapter(normalise(x))` 與 `Demucs.forward(x)` 在
   `valid_length(3000) = 3157` 個樣本上 `atol=1e-4` 相等。
3. `test_dns48_streams_exactly`（`:40`）—— `assert_streams_equal`，`hops=[256, 768, L]`、`length_step=256`、
   一組隨機切塊、`atol=1e-4`；並 assert `min_hop == 256`。

## 4. 練習

**E1.** 用 CONVT 規則從 `up_0_conv` 的 `a`、`b` 推出 `up_1_conv` 的，再推 `encoder_0_0` 的 `b`。

<details><summary>參考解答</summary>

`up_0_conv` 有 `S = 1/2, a = −111/2, b = 111/2`。`k_eff = 223, s = 2, p = 111` 的 CONVT：
`S' = 1/4`、`a' = −111/2 + (111 − 223 + 1)/2 · (1/2) = −111/2 − 111/4 = −333/4`、
`b' = 111/2 + (111/2)·(1/2) = 333/4`。接著 `S = 1/4` 上的 WINDOW `k = 8, s = 4, pl = 0`：
`b = 333/4 + (8 − 1 − 0)·(1/4) = 340/4 = 85`，`a` 不變，`S = 1`。與報表第 8-9 行相符。
</details>

**E2.** 如果把 `x = x / (self.floor + x.mean(1, keepdim=True).std(-1, keepdim=True))` 放*進* `DemucsStreamable.forward`
會怎樣？錯誤訊息點名哪個 node？哪個 zoo 模型示範同樣的拒絕？

<details><summary>參考解答</summary>

`std(dim=-1)` 是沿時間軸的 reduction：`_dim_op`（`registry.py:648-649`）丟出
`UnsupportedOpError("std", "operates along the time axis (not streamable)")`。與 `model_zoo/unsupported.py:23`
的 `bad_mean_over_time` 是同一種拒絕（第 18 章）。這正是 adapter 把正規化交給*呼叫端*的原因。
</details>

**E3.** 範例以 `hop = 256` 串流。`hop = 512` 會改變報表的什麼？`hop = 300` 又會怎樣？

<details><summary>參考解答</summary>

`hop = 512` 是 `min_hop` 的倍數，所以 warm-up 後每次呼叫的 shape 仍固定；`in/call` 與 `out/call` 加倍，演算法
latency 變成 `763 + 512` 個樣本，steady keeping buffer 不變（依 steady-state 定理，state 大小對 `T` 的依賴只到常數），
working buffer 變大。`hop = 300` 不是倍數：`analyze` 會警告（`analysis.py:313-315`），結果仍精確，但 shape 會以
`lcm(300, 256)/300` 次呼叫為週期變動，而報表的 steady 數字取自 `T_max`，那是 `hop` 的倍數。
</details>

**E4.** 驗算 `add_4` 的 keeping bytes：`encoder_0_3` 輸出的 427 幀。channel 數是多少？為什麼 warm-up 期間的最大值
（595 幀）會超過 steady 值？

<details><summary>參考解答</summary>

`81 984 / (427 × 4) = 48` 個 channel（dns48 的第一層 hidden 寬度）。Warm-up 期間 decoder 分支在整個 680 樣本的
encoder lookahead 到齊前什麼都不吐，而 encoder 分支持續產出，所以 surplus 在 595 幀達到峰值，之後兩側每次呼叫各前進
256 幀，就穩定在 427 —— 第 11 章 `max_frames > steady_frames` 的 `sync` state。
</details>

## 下一章

[第 17 章 — 案例：影像 backbone 對照 `google-research/receptive_field`](ch17_case_study_rf_backbones_zh.md)：
在八個 TF-slim backbone 上對 receptive-field 算術做外部驗證，以及兩種 `SAME` 慣例。
