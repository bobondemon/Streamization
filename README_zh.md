# Streamization — 串流化：offline 模型進，即時串流模型出，結果分毫不差。

English version: [README.md](README.md)

把一個以 `torch.fx.GraphModule` 表示的 **offline** 序列模型，轉成沿著指定時間軸逐 chunk 處理的 **streaming** `torch.fx.GraphModule`，並回報每個 node 的 receptive field（感受野）/ frame rate（幀率）/ padding / buffer 記憶體。

```python
import torch, torch.fx as fx
from streamization import streamize

gm = fx.symbolic_trace(model.eval())
result = streamize(gm, example_input, time_dim=-1)   # example_input：一條序列，例如 (B, C, T)

print(result.analysis)          # 每個 node 一列的表格 + 最小 hop、receptive field、lookahead、keeping / working buffer

runner = result.runner()        # 幫你保管 state
for chunk in chunks:            # 任意 chunk 長度；result.hop（= 最小 hop）可讓每次呼叫的 shape 固定
    y = runner.feed(chunk)      # warm-up 期間（lookahead）可能比預期短
y_tail = runner.flush()         # 串流結尾：注入每一層的 right padding，吐出剩餘的幀
```

對 **任何** 切塊方式，`torch.cat([y_1, ..., y_n, y_tail], time)` 都等於 `gm(x)`（allclose）。

## 安裝（uv 管理的虛擬環境）

`uv.lock` 鎖定所有相依套件，環境可重現；`.python-version` 把直譯器固定在 3.10（機器上沒有的話 uv 會自動下載）。

```bash
uv sync --all-extras                                          # 依 uv.lock 建立 .venv：streamization + torch + numpy + pytest + soundfile + torchao + executorch + einops
uv pip install --python .venv/bin/python --no-deps denoiser   # 選用：pre-trained 的 Demucs dns48（權重第一次使用時下載）
```

`denoiser` 刻意不放進 lock：它的 metadata 要求 `torchaudio`、`hydra-core<1.0`、`sounddevice` 等六個套件，會為了一個選用範例把 `torchaudio` 和 `torch` 綁死。`--no-deps` 只安裝模組本身，這正是 `examples/demucs_dns48.py` 所需要的全部。

注意：之後再跑一次單純的 `uv sync` 會讓環境完全對齊 lock，因此會 **移除** `denoiser`；要保留請用 `uv sync --all-extras --inexact`。

要更動相依套件：修改 `pyproject.toml` 後執行 `uv lock`（或用 `uv lock --upgrade-package torch` 只動一個 pin），再 `uv sync --all-extras`。`uv.lock` 要和 `pyproject.toml` 的變更一起 commit。

下面所有指令都假設使用專案的 venv（`.venv/bin/python`）；需要選用套件的 `tests/` 與 `examples/` 在套件缺席時會自行跳過。

## 你會得到什麼

`streamize()` 回傳一個 `StreamizeResult`：

| 欄位 | 意義 |
|---|---|
| `forward_gm` | `forward(x_chunk, *states) -> (y_chunk, *new_states)`；純函數、無副作用 |
| `flush_gm` | `flush(x_last, *states) -> (y_tail, *residual_states)`；`x_last` 可以是空的 |
| `state_specs` | 每個攜帶的 tensor 一個 `StateSpec`：所屬 node、角色、shape（`'T'` = 時間、`'B'` = batch）、dtype、init / steady / max 幀數與 bytes |
| `init_state(batch_size)` | 初始 state（left padding 的值、RNN 的零 hidden state） |
| `hop`、`min_hop` | 每次呼叫的幀數；若是 `min_hop` 的倍數，warm-up 後每次呼叫的 shape 都固定 |
| `analysis` | `Report`（表格、dict、keeping / working buffer） |

報表對每個 node 列出：有效 kernel `k`、stride `s`、左 / 右 padding、累積 stride `S`（每個輸出幀對應幾個網路輸入幀）及其倒數 rate、相對於錨點 `j*S` 的 receptive-field 偏移 `[a, b]`、總 receptive field、lookahead、每次呼叫的輸入 / 輸出幀數、state 幀數、keeping bytes，以及該 node 執行時同時存活的峰值 bytes。

* **keeping buffer** — 呼叫之間攜帶的記憶體（conv 的 FIFO、分支對齊用的 delay line、transposed-conv 的 overlap tail、RNN hidden state）。同時回報 steady state 與 warm-up 期間的最大值。RNN 之後 receptive field 回報為 `inf`（hidden state 依賴整段過去），但 buffer 分析仍然精確：state 需要持有多少，取決於穿過 RNN 後仍然有限的 lookahead `b`，而非 `a` 往回延伸多遠。
* **working buffer** — 一次 steady-state 呼叫中同時存活的 tensor storage 峰值，以 `fx.Interpreter` 實測（view 共用 storage，不重複計算）。
* **最小 hop（minimal hop）** — 所有累積 stride 分子的 `lcm`；例如 conv(s=2) → convT(s=3) → conv(s=2) 的 rate 是 1、1/2、3/2、3/4，最小 hop 就是 4 個輸入幀（每次呼叫 4 → 2 → 6 → 3 幀）。
* **分支對齊（branch alignment）** — 對每個多輸入 node（`add`、`cat`…）報表列出各分支的 receptive-field 偏移 `[a, b]`、中心 `(a + b) / 2`，以及串流 graph 為了對齊而讓該分支延遲的幀數（插入的 delay-line state）。中心不一致的分支會被標記為 `MISALIGNED` — 這就是 Distill 文章的對齊準則（見下）。

```
branch alignment (multi-input nodes; offsets in net-input frames, delay in frames of that branch):
  add:   relu [0, 2] centre=1   delay=0 | relu_1 [-1, 1] centre=0 delay=1  -> MISALIGNED centres (spread 1; re-aligned by delay lines)
  add_1: add [-1, 2] centre=1/2 delay=0 | x [0, 0] centre=0 delay=2        -> MISALIGNED centres (spread 1/2; re-aligned by delay lines)
```
（`to_dict()["sync"]` 帶有同樣的資訊。）

## 語意：exact FIFO

每個 temporal node 保有一個 input FIFO，初始內容是該層的 **left padding**（零，max-pooling 則是 `-inf`）。每次呼叫它把新幀接上去，吐出所有已完全確定的輸出幀，其餘留著。因此

* 最前面幾次呼叫吐出的幀較少（可能為零）— 這就是網路的 **lookahead** — 而最後幾幀要等 `flush()` 才會出現，`flush()` 會把每一層 **自己的 right padding** 餵給它（對網路輸入補零是錯的，因為深層有 bias 與非線性）；
* lookahead 不同的分支（residual、U-Net skip）會用 delay-line FIFO 重新對齊；
* 結果與序列怎麼切塊無關，並且與 offline 模型 `allclose`。

分析遵循 [Araujo et al., *Computing Receptive Fields of Convolutional Neural Networks*, Distill 2019](https://distill.pub/2019/computing-receptive-fields/) 的 receptive-field 算術，推廣到任意 DAG 與分數 frame rate（transposed convolution、upsampling）。

### 多路徑 graph 的對齊問題

Distill 文章指出多路徑網路的分支可能有兩種 *misaligned*（未對齊）：

1. **effective stride 不同** — 兩條分支以不同的 rate 產生特徵。這種分支只有在某個依賴長度的 op（adaptive pooling、依資料的 slice）強迫兩者長度相等時才能逐元素合併；那些 op 會被拒絕，而且分析還會檢查每個多輸入 node 的所有輸入累積 stride 是否相同（`AlignmentError`）。所以有這個問題的 graph 到不了 builder。
2. **receptive-field 中心不同** — 例如只有一條分支用不對稱 padding。offline 模型仍然是定義良好的函數，只是各分支的 lookahead 不同。串流 graph 在合流 node 為每個分支加上 delay-line FIFO（大小由各分支的幀數模擬導出），結果仍然精確。報表把這些 node 標記為 `MISALIGNED` 並顯示插入的延遲，因為中心不一致通常是模型作者會想知道的事。

任何通過分析的 graph 都必定存在 steady state：在最小 hop 的倍數下，每個 node 吐出的幀數是呼叫次數的仿射函數且斜率相同，所以 warm-up 之後每個 state 的大小都是常數（hop 不是 `min_hop` 的倍數時則是週期性的：以 `min_hop` 個輸入幀為週期，也就是每 `lcm(hop, min_hop) / hop` 次呼叫重複一次）。

## 支援的 op（v1）

* pointwise：activation、BatchNorm（eval）、非時間維上的 LayerNorm / Linear / softmax / reduction、與常數廣播的逐元素運算、dropout（eval）
* in-place 寫入（獨立一行的 `a.add_(1)`、`torch.relu_`、`F.relu(a, inplace=True)`、`inplace=True` 的 module、`out=a`）：之後讀這個 tensor 的 op 會和 offline 一樣看到寫入後的值，也絕不會寫進呼叫端的 chunk
* layout：`transpose / permute / view / reshape / flatten / unsqueeze / squeeze / contiguous / getitem`（時間軸的裁切 `x[..., c:]`、`x[..., :-c]` 變成 delay / hold state）
* window：`Conv1d / Conv2d`、`MaxPool / AvgPool`（1d / 2d）、`F.pad`、`ConstantPad*` — 時間可以是任一空間軸
* 多輸入 op（`add`、`mul`、`cat`、`stack`、`where`…），自動分支對齊
* `nn.RNN / GRU / LSTM`（單向；攜帶 hidden state），batch 與其他維度合併時也可以（`(B·F, T, C)`，每個頻率一條序列）
* 把時間摺進 batch 維，用 `reshape` / `view` / `flatten` 做 `(B, T, F, C) -> (B·T, F, C)`：這些 row 是 batch-major 的幀，所以直到反向 reshape 之前都必須是逐幀的 op — pointwise / layout op，以及把這些 row 當成 *batch* 的 RNN（雙向也可以），就像 dual-path RNN 的 intra-frame 路徑。`nn.MultiheadAttention` 的 out-projection 用的 time-major 摺疊 `(T, B, E) -> (T·B, E)` 也一樣處理；反摺疊必須還原摺疊時的順序
* `ConvTranspose1d / 2d`（overlap-add，或 sub-pixel 改寫）、`nn.Upsample / F.interpolate`（`nearest`、整數倍），以及把時間與內側維度交錯的 reshape / flatten（`(…, T, s) -> (…, T·s)`，rate × s）
* 沿時間的滑動統計，因果，帶一個 accumulator frame 串流（`Kind.SCAN`）：沿時間的 `torch.cumsum`，以及 `streamization.linear_scan`（`s_j = decay·s_{j-1} + x_j`，不透明 op，任何長度都精確、可訓練）。建立在上面的現成 module（子套件 `streamization.ops`，也從 `streamization` 匯出）：`CumulativeMean`（累積平均，因果的 global average pool）、`CumulativeLayerNorm`（Conv-TasNet 的 cLN，因果版的 `GroupNorm(1, C)`）、`ExponentialMovingAverage`
* 滑動視窗統計：沿時間的 `Tensor.unfold(time_dim, size, step)` 就是一般的 window op，對視窗維做任何 reduction（mean、var、max、`median(dim).values`…）都是逐幀的。`SlidingWindowStat("mean" | "sum" | "var" | "std" | "max" | "min", window, causal=...)` 只對真的存在的幀取平均，不像 `F.pad` + `avg_pool1d` 會把 padding 的 0 平均進去
* 有界視窗的 attention：`streamization.WindowAttention(embed_dim, num_heads, past, future=0)`（batch-first，`time_dim=1`）與函式形式的 `window_attention(q, k, v, past, future)`（`(..., T, D)`）。第 `i` 幀看第 `i - past .. i + future` 幀；它由 `F.pad` 與 `Tensor.unfold`（一般的 window op）組成，softmax 在視窗維上，所以 state 是最近 `past + future` 幀的 key / value，`future` 幀的 lookahead 讓輸出延遲那麼多。`past` 必須是有限整數：純因果 attention 也是精確的，但 cache 會隨序列變長，所以拒絕
* 沒有任何一幀去看別的幀時，融合的 `F.scaled_dot_product_attention`（以及 export 圖裡的 ATen 形式）：時間在 q、k、v 的 batch 維（幀內的 attention，例如跨頻率 bin），或只在 q 的 query 軸、key / value 不帶時間（每一幀去查一個固定的 memory）。時間在 key 軸、沿時間的 `is_causal=True`、`dropout_p > 0` 仍然拒絕
* 沿時間的融合 self-attention，若 `attn_mask` 是只由長度算出的有界帶狀（用 `arange` 手刻的滑動視窗、經 `torch.export` 的 `self.band[:T, :T]`、每個 head 不同的 ALiBi bias）：`streamize` 會在幾個長度下檢查 mask，並把這個 op 精確地改寫成 `window_attention(q, k, v, past, future, bias=..., scale=...)`。不是這種帶狀的 mask 會在 SDPA node 上連同原因一起被拒絕。帶這種 mask 的 `nn.MultiheadAttention` 經 `export_for_streaming` 可以串流（fx 無法 trace 這個 module）
* 沿時間的絕對位置：`T` 是時間長度時的 `torch.arange(T)`（正弦位置編碼、rotary / RoPE 的角度、`Embedding(arange(T))`），以及切到長度的表（`self.pe[:, :T]`，學出來的表或經 `torch.export` 的正弦表）。`streamize` 會把兩者改寫成 int64 的幀計數器（已送入幀數的累加，`Kind.SCAN`，串流多長都精確）以及用它做的 `index_select`，所以有界 attention 前先對 q / k 做 RoPE 也能精確串流。切片的表會限制串流的長度，就像它限制 offline 模型一樣。（以長度切片的 *buffer* 會讓 `fx.symbolic_trace` 本身失敗；請用 `export_for_streaming` 匯出模型，或把表留成 parameter。）以帶時間的 index 做的 `nn.Embedding` / `index_select`，以及只有一個向量帶時間的 `torch.outer`，沿時間都是 pointwise
* 時間是 batch 維（幀被摺進 batch）時的 `GroupNorm` / `InstanceNorm`；`max / min / median(dim)` 的 `(values, indices)`；`zeros_like / ones_like / full_like`；`weight_norm`（`export_for_streaming` 時烘進權重）

以 `UnsupportedOpError` / `AxisTrackingError` 指名 node 拒絕：任何把整條序列的幀混在一起的 op（沿時間的 attention：時間在 key 軸且沒有帶狀 mask 的 `nn.MultiheadAttention` / `F.scaled_dot_product_attention`、`is_causal=True`、沿時間的 softmax / normalisation / reduction、adaptive pooling、把時間合併掉的 flatten、`arange(0, T)` / `table[:T]` 以外的位置寫法，例如 `arange(1, T + 1)` 或 attention mask 之外的兩兩偏移）、沿時間的雙向 RNN、沿摺疊時間軸的 window / RNN / crop、`ceil_mode` pooling、有時間 padding 的 `count_include_pad=False`、linear interpolation、時間軸的 strided / prefix slice、`padding_mode != 'zeros'`、會透過另一個 tensor（view、`detach`、被寫 view 的 base）讀到或會改動模型所讀模組狀態的 in-place 寫入（`x * self.p.clamp_(0)`：請改用 `clamp`）、只由模組狀態算出、又寫回模組狀態的 in-place 寫入（`self.n += 1`，trace 時它會被執行一次而不是被記錄下來；錯誤訊息指名該 buffer，模型的值維持不變）、改成 out-of-place 就會改變 dtype 的 `+=`。未知的 op 也會被拒絕；`streamization.registry.register_pointwise(target)` 可宣告某個 op 沿時間是 pointwise。

## 教它你自己的 op

新增一個 op 分成兩半，兩半都不需要改 library。**handler** 說這個 op 對時間軸做了什麼；
**recipe** 說拿到一段 buffer 好的 chunk 要怎麼算。`scoped()` 可以把兩者一起還原，
所以註冊不必是全域且永久的：

```python
from streamization import Kind
from streamization.registry import (handler_for, recipe_for, single_time_input,
                                    const_spec, window_spec, EmitCtx)

@handler_for(CausalAvgPool1d)                 # 對時間軸做了什麼
def causal_avg_spec(ctx):
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    k = ctx.module.k
    #                      t, k, s, d,    pl, pr, pad_value, ki, recipe_args
    return window_spec(ctx, t, k, 1, 1, k - 1, 0, 0.0, 0, {"type": "causal_avg", "k": k})

@recipe_for(Kind.WINDOW, "causal_avg")        # 拿到 chunk 要怎麼算
def causal_avg_emit(ec: EmitCtx):
    # ec.x 前面已經接上 k-1 幀的歷史，所以這裡刻意沒有 F.pad
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```

長度探測會幫你檢查 handler：`pl` 寫錯時 `classify_graph` 會報出它預期的幀數，而不是安靜地
產生錯誤的串流結果。`register_pointwise` 是最常見情況的一行寫法，也可以當 class decorator。

## torch.export 與 PT2E 量化

`streamize()` 也接受 `torch.export` 產生的 graph，包含 PT2E 量化後的模型（PTQ 或 QAT），並以**量化後的** offline 模型驗證串流結果。串流模型還可以凍結成靜態 graph，lower 到整數 backend，例如 ExecuTorch + XNNPACK。

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # 以動態時間軸做 torch.export
prepared = prepare_pt2e(gm, quantizer)                    # 例如 ExecuTorch 的 XNNPACKQuantizer
for utt in calibration_set:
    prepared(utt)
result = streamize(convert_pt2e(prepared), x)             # 串流化 int8 模型，用法同上

steady = result.export_steady(hop=result.min_hop, static_warmup=True)   # 給 backend 的靜態 graph
ep = steady.export()                                      # 暖機呼叫另有 steady.warmup[k].export()
```

* PTQ 與 QAT 都支援，也可以用串流資料做校正。
* 暫存的幀保持 int8；transposed conv 會改寫成和一般 conv 一樣能量化、能融合的形式；RNN 經過 `torch.export` 仍保持動態長度。
* 在 XNNPACK 上，串流結果與 lower 到 XNNPACK 的 offline 模型逐 bit 相同。
* 已在真實模型上驗證：GTCRN 在 VoiceBank-DEMAND 上，float 的 PESQ 為 2.87（與論文相同），mixed precision 的 QAT 為 2.76，而且每個量化模型串流後的分數都和它的 offline 模型完全相同。

運作原理、實測結果與限制：[docs/pt2e_zh.md](docs/pt2e_zh.md)（English: [docs/pt2e.md](docs/pt2e.md)）。需要 `pt2e` extra（lower 還需要 `executorch`）。

## 串流化你自己的 backbone

`streamize()` 可以用在任何 `nn.Module` / `GraphModule` 上；model zoo 只是回歸測試的語料庫。真實模型通常需要先包一層薄薄的 **adapter**，因為它們的 `forward` 常把可串流的核心包在整句層級的 glue 裡：

* 整段訊號的統計量（`x / x.std()`）、依長度的 padding（`F.pad(x, (0, valid_length(L) - L))`）與最後的裁切（`x[..., :L]`）→ 移到模組外面 / 對 valid length 直接拿掉；
* 用 `stack` / strided view 寫的重取樣 → 改寫成等價的 `ConvTranspose1d` / `Conv1d`；
* `skip[..., :x.shape[-1]]` 這類動態 slice → 長度合法後直接寫成 `x + skip`。

只接受長度 `L0 + k·P` 的模型（valid conv + skip connection）應該把 `length_step=P` 傳給 `streamize()`；否則時間軸分析會先試 2L，再自動搜尋共同週期。把改好的模型註冊到 `model_zoo`（可選 `hops=`、`length_step=`，以及需要下載權重時的 `ZooUnavailable` 保護）就能納入回歸測試。

### 真實 pre-trained 模型：Demucs dns48（facebookresearch/denoiser）

[`model_zoo/pretrained_demucs.py`](model_zoo/pretrained_demucs.py) 改接了 causal 即時語音增強模型 `dns48`（18.9 M 參數，權重由 `denoiser` 套件下載，見安裝）：sinc 的 `upsample2` / `downsample2` 改成固定 kernel 的 transposed / strided convolution（與原版相等到 ~1e-6），normalisation 由呼叫端套用，其餘全部原樣重用，所以 adapter 在 valid length 上等於原始的 `Demucs.forward`（`tests/test_pretrained_demucs_dns48.py`）。`.venv/bin/python examples/demucs_dns48.py` 會下載一段 5 秒的 VOiCES 含噪語音（torchaudio 教學素材）並回報：

| | |
|---|---|
| 最小 hop | 256 samples = 16 ms |
| offline 模型的演算法 lookahead | 763 samples = 47.7 ms（非 causal 的 sinc 重取樣 + valid conv） |
| stream vs offline（16 ms chunk + flush） | 最大絕對差 7e-8，SNR 109 dB |
| keeping / working buffer | 187 KiB / 701 KiB，32 個 state tensor（skip-connection 的 delay line 最長 427 幀） |
| 作者手寫的 `DemucsStreamer` | latency 41 ms，但對 offline 模型只有 7.7 dB SNR（running normalisation、較短的 lookahead） |

### 真實 pre-trained 模型：GTCRN（ICASSP 2024）

[`model_zoo/pretrained_gtcrn.py`](model_zoo/pretrained_gtcrn.py) 串流化 GTCRN（[Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources", ICASSP 2024](https://github.com/Xiaobin-Rong/gtcrn)，48 k 參數，DNS3 checkpoint）：這是 STFT domain 的模型，和 Demucs 是不同的家族 — 在 (時間, 頻率) 上的 2-D conv、時間上 causal 的 dilated conv、ConvTranspose2d decoder、沿時間的 GRU attention，以及兩個 dual-path RNN，其 intra-frame 的雙向 GRU 沿頻率跑，並且**把時間摺進 batch 維**。程式碼、checkpoint 與作者手寫的串流模型在第一次使用時從固定的 commit 下載。adapter 以相同的參數名稱重新宣告架構，只改寫無法 trace 的部分 — 沿頻率的 `nn.Unfold` 改成 one-hot depthwise conv、`torch.chunk` 改成 slice、`einops.rearrange` 改成 stack / flatten — 與官方 `GTCRN.forward` 逐 bit 相同（`tests/test_pretrained_gtcrn.py`）。STFT / iSTFT 留在外面，就像 Demucs 的 normalisation；串流單位是一個 STFT 幀。`.venv/bin/python examples/gtcrn_dns3.py` 用同一段 VOiCES 音檔執行：

| | |
|---|---|
| 最小 hop / lookahead | 1 個 STFT 幀 = 16 ms / 0 幀（演算法 latency = 32 ms 的 STFT window） |
| stream vs offline（1 幀 chunk） | float64：1e-14；float32：頻譜最大絕對差 2e-6，波形 SNR 120 dB |
| keeping / working buffer | 70.5 KiB / 143 KiB，48 個 state tensor |
| 作者手寫的 `StreamGTCRN` | cache 大小**同樣是 70.5 KiB**（conv / TRA-GRU / inter-RNN）；它的輸出與我們的相差 5e-7 |

## Model zoo

`model_zoo/` 有 156 個模型（conv、pool、residual、layout、RNN、transposed conv / upsample、語音風格的組合模型、位置編碼與 RoPE、pre-trained Demucs 與 GTCRN adapter、下面 receptive-field 驗證用的影像 backbone，以及必須被拒絕的模型）。`tests/test_model_zoo.py` 用多種 hop（1、最小、倍數、非倍數、隨機切塊）串流每一個模型，並檢查與 offline 模型 `allclose` 且長度完全一致；端到端的逐步示範見 `examples/crnn.py`。

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings                  # 全套測試（數分鐘）
.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow"    # 快速子集（約一分鐘），CI 在每個 PR 上跑的就是這個
.venv/bin/python -m pytest -p no:logging -p no:warnings -m slow          # 只跑慢的測試
.venv/bin/python examples/crnn.py
.venv/bin/python examples/demucs_dns48.py   # 需要安裝章節的選用套件，以及下載權重 / 音檔的網路
.venv/bin/python examples/gtcrn_dns3.py     # 需要下載 GTCRN 程式碼 / checkpoint 與音檔的網路
.venv/bin/python examples/gtcrn_pt2e.py     # 在 VoiceBank-DEMAND 上做 PTQ / QAT，比較 offline 與串流（約一小時）
.venv/bin/python examples/gtcrn_xnnpack.py  # 同樣的 int8 模型在 XNNPACK 上，串流與 offline 逐 bit 比較（約 55 分鐘）
.venv/bin/python examples/rf_backbones.py
```

測試 marker（登記在 `pyproject.toml`）：`slow` 涵蓋 `tests/test_lowering.py`、pre-trained 測試，以及最重的幾個 zoo 模型的測試（名單在 `tests/conftest.py`，依 `--durations` 實測決定）；`network` 標記會下載 pre-trained 權重或上游程式碼的測試（一定同時是 `slow`）。直接跑 `pytest` 仍然會跑全部。`tests/test_property_chunking.py` 與 `tests/test_property_fuzz.py` 是 Hypothesis 的 property 測試：前者對每個 zoo 模型用生成的 chunking（空 chunk、最小 hop 前後各一個 frame、整段一個 chunk）串流，後者連模型、shape 與 chunking 都是生成的；失敗時 Hypothesis 會縮到最小案例，`STREAMIZATION_EXAMPLES=1500 pytest tests/test_property_fuzz.py` 可把同一批測試當成長時間搜尋來跑。另外三個檔案從別的角度檢查串流與分析：`tests/test_differential.py`（生成的模型上比對 offline、eager 串流與 steady graph）、`tests/test_metamorphic.py`（重用的 runner 不殘留上一個 stream；輸入前補零則輸出平移）、`tests/test_analysis_empirical.py`（宣稱的 receptive field 與 state 大小，對照 autograd 與 runner 實際量到的）。`tests/test_error_paths.py` 在生成的模型裡混入一個不支援的 op（沿時間的 reduction、flip、reflect pad、attention 等），要求 `streamize` 要嘛丟出指名節點的錯誤、要嘛串流得完全正確，絕不能接受了卻串流錯誤。Mutation testing 要手動跑（`uv pip install mutmut`，然後 `.venv/bin/python -m mutmut run`；設定在 `pyproject.toml`，對 `analysis.py` 與 `builder.py` 變異、用快速子集當測試）：2787 個 mutant，補上它找到的缺口後只剩 5 個存活，而那 5 個都是等價的。CI（`.github/workflows/ci.yml`）在每個 pull request 與推到 `master` 時，用 `dev` 與 `pt2e` extra 跑 `-m "not slow"`；手動觸發（`workflow_dispatch`）與每週一次時，再加上 `executorch` 跑 `-m "not network"`。

## 對照 `google-research/receptive_field` 驗證

[google-research/receptive_field](https://github.com/google-research/receptive_field) 是同一篇 Distill 文章的參考實作（前身是 `tf.contrib.receptive_field`）。它的 README 公布了一組 TF-slim backbone 的 receptive field、effective stride 與 effective padding，正好可以外部檢驗 `analysis.py` 的算術。兩套詞彙描述的是同一個區間 — 輸出 `j` 讀取輸入 `[j*S - padding, j*S - padding + rf - 1]`：

| 參考實作 | streamization |
|---|---|
| receptive field | `rf = b - a + 1`（`Report.receptive_field`） |
| effective stride | `S`（`Report.effective_stride`） |
| effective padding | `-a`（`Report.effective_padding`） |

[`model_zoo/rf_backbones.py`](model_zoo/rf_backbones.py) 把那些 backbone 移植到 PyTorch。它們是影像 CNN，所以時間軸取 `NCHW` tensor 的 `H` 軸（`time_dim=2`）；網路在 `H` 與 `W` 上對稱，因此單軸結果就是公布的數字。有兩種「SAME」慣例必須忠實重現 — 它們不改變 receptive field，但會改變 effective padding：TF 的 `padding='SAME'` 補 `max(k - s, 0)`（所以 3x3 stride-2 的層 `pad_left = 0`），而 slim 的 `resnet_utils.conv2d_same` 補 `k - 1`、*與 stride 無關*（同一層 `pad_left = 1`）。`slim.max_pool2d` 預設是 `VALID`。

`.venv/bin/python examples/rf_backbones.py` 把每一個都串流化並印出：

| 模型 | receptive field | effective stride | effective padding | stream vs offline |
|---|---|---|---|---|
| alexnet_v2 | 195 | 32 | 64 | 6.7e-08 |
| vgg_16 | 212 | 32 | 90 | 2.2e-08 |
| mobilenet_v1 | 315 | 32 | 126 | 7.6e-19 |
| mobilenet_v1_075 | 315 | 32 | 126 | 2.2e-19 |
| resnet_v1_50 | 483 | 32 | 239 | 1.7e-08 |
| resnet_v1_101 | 1027 | 32 | 511 | 3.0e-08 |
| resnet_v1_152 | 1507 | 32 | 751 | 1.7e-08 |
| resnet_v1_200 | 1763 | 32 | 879 | 2.2e-08 |

八個全部與參考表完全相符。`tests/test_receptive_field_reference.py` 斷言這些數字（並確認 autograd 對 `resnet_v1_50` 每一列的實際依賴正好是 `[j*S + a, j*S + b]`）；因為這些模型註冊在 zoo 裡，`tests/test_model_zoo.py` 也會檢查它們串流精確。參考表中的四個 Inception 變體（`inception_v2/v3/v4`、`inception_resnet_v2`）尚未移植。

## 備註 / 限制

* 「精確」指的是 fp32 下的 `torch.allclose(rtol=1e-5, atol=1e-6)`（不同 chunk 長度可能走到不同的 kernel）。
* warm-up 期間 shape 會變；warm-up 之後且 hop 是 `min_hop` 的倍數時 shape 固定。
* 只支援一個帶時間軸的 tensor 輸入；`init_state` 的 batch 大小預設為範例輸入的。
* 結果和模型共用參數與 buffer，所以 `streamize` 之後的就地更新（`load_state_dict`、EMA）會反映到串流。只算一次的值跟不上 —— sub-pixel transposed conv 的權重、帶狀 attention mask 的 bias、整數 state 的 padding、trace 時只由 buffer 算出的值（`-self.slopes`、`float(self.alpha)`）—— 這時開始串流會丟出 `StaleResultError`：請重新 streamize。替換 tensor 物件（`model.buf = t`、`load_state_dict(assign=True)`）也需要重新 `streamize`，而且偵測不到；設定的改動（`.train()`）同理。
* 對 tensor 做 `+=` 是一次寫入，但 `fx.symbolic_trace` 會把它記成 `a = a + b`：把 `nn.Module` 交給 `streamize`，會看到這次寫入的別名就會被拒絕；你自己 trace 的圖裡，這次寫入已經消失。leaf module 內部繞過 version counter 的寫入（`x.data`、numpy）同樣看不到。
* export / 量化後的 graph 另有限制：見 [docs/pt2e_zh.md](docs/pt2e_zh.md#限制)。
* receptive-field 的區間界限在整數 stride 的路徑上是緊的，跨分數 rate 時是超集合。

## Roadmap / TODO

* linear / bilinear interpolation、`ceil_mode` pooling、有時間 padding 的 `count_include_pad=False`、reflect / replicate / circular padding、沿時間的 STFT / iSTFT。
* 純因果 attention（KV cache 無上界）與 block-wise attention（目前拒絕；有界視窗 attention 已由 `WindowAttention` 與帶狀 mask 的融合 SDPA 支援）。
* ~~經 `torch.export` 的帶狀 mask `nn.MultiheadAttention`~~（已完成：它的 out-projection 的 time-major 摺疊 `(T·B, E)` 和 batch-major 摺疊一樣被追蹤）。
* 對摺進 batch 維的幀做 conv / pool（沿頻率的逐幀 CNN）：和摺疊的 RNN 一樣是逐幀的，但目前會被拒絕，因為 window handler 只在空間軸上找時間。
* 多個帶時間軸的輸入；模型帶常數 `h0` 時允許 `init_state` 用不同的 batch 大小。
* 跨分數 rate 路徑的精確（非區間）receptive-field 集合。
* ~~**PT2E 量化**~~（已完成，並提供給 backend 用的 steady-state 與靜態暖機 graph）。相關的待辦列在 [docs/pt2e_zh.md](docs/pt2e_zh.md#roadmap)。
