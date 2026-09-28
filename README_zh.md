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
* layout：`transpose / permute / view / reshape / flatten / unsqueeze / squeeze / contiguous / getitem`（時間軸的裁切 `x[..., c:]`、`x[..., :-c]` 變成 delay / hold state）
* window：`Conv1d / Conv2d`、`MaxPool / AvgPool`（1d / 2d）、`F.pad`、`ConstantPad*` — 時間可以是任一空間軸
* 多輸入 op（`add`、`mul`、`cat`、`stack`、`where`…），自動分支對齊
* `nn.RNN / GRU / LSTM`（單向；攜帶 hidden state），batch 與其他維度合併時也可以（`(B·F, T, C)`，每個頻率一條序列）
* 把時間摺進 batch 維，用 `reshape` / `view` / `flatten` 做 `(B, T, F, C) -> (B·T, F, C)`：這些 row 是 batch-major 的幀，所以直到反向 reshape 之前都必須是逐幀的 op — pointwise / layout op，以及把這些 row 當成 *batch* 的 RNN（雙向也可以），就像 dual-path RNN 的 intra-frame 路徑
* `ConvTranspose1d / 2d`（overlap-add，或 sub-pixel 改寫）、`nn.Upsample / F.interpolate`（`nearest`、整數倍），以及把時間與內側維度交錯的 reshape / flatten（`(…, T, s) -> (…, T·s)`，rate × s）

以 `UnsupportedOpError` / `AxisTrackingError` 指名 node 拒絕：任何把整條序列的幀混在一起的 op（attention、沿時間的 softmax / normalisation / reduction、adaptive pooling、把時間合併掉的 flatten、位置 `arange`）、沿時間的雙向 RNN、沿摺疊時間軸的 window / RNN / crop、`ceil_mode` pooling、有時間 padding 的 `count_include_pad=False`、linear interpolation、時間軸的 strided / prefix slice、`padding_mode != 'zeros'`。未知的 op 也會被拒絕；`streamization.registry.register_pointwise(target)` 可宣告某個 op 沿時間是 pointwise。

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

`streamize()` 也接受 `torch.export` 產生的 graph — `ExportedProgram`、`ep.module()`，或 PT2E 量化之後的結果 — 並以 **量化後的** offline 模型作為串流結果的驗證基準：

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # 以動態的時間（與 batch）軸做 torch.export
prepared = prepare_pt2e(gm, quantizer)
for utt in calibration_set:                               # 也可以串流校正 — 見下
    prepared(utt)
quantized = convert_pt2e(prepared)
result = streamize(quantized, x)                          # q/dq op 是 pointwise；conv FIFO、RNN state 照常
```

* 上面表格裡每一類 op 都有對應的 ATen 形式（`aten.conv1d.default`、`aten.slice.Tensor`、`aten.lstm.input`…）；74 個非報錯的 zoo 模型 export 後都能串流，其中 71 個量化後與量化的 offline 模型在 float32 捨入誤差內一致，大多數完全相同（`tests/test_export.py`、`tests/test_pt2e.py`）。
* RNN：torch.export 會把每個 `nn.GRU / LSTM` 的序列長度寫死，並把權重匯出成常數副本，所以 `export_for_streaming` 把它們匯出成與 ATen 同 schema 的 `streamization::gru / lstm / ...` op — 長度保持動態，數值與梯度相同（QAT 可以訓練）。`SteadyGraph.export()` 會把它們轉回 ATen 給 backend；offline 圖請自己呼叫 `rnn_ops_to_aten`（`streamization/rnn_ops.py`）。
* export 的鷹架 — 執行期的 shape guard、`aten._assert_*`、pytree codegen、dead node — 會被移除；不會修改 export 出來的模組本身。
* 靜態量化沿時間是 pointwise：`convert_pt2e` 之後每個 scale / zero point 都是常數。per-channel 只要 channel 軸不是時間軸就沒問題。動態 per-tensor 量化（`choose_qparams`）會被拒絕 — 它的 scale 來自整條序列；per-token 動態量化在時間軸不是最後一維時可以串流。
* *prepared* graph 也能串流化，所以可以 **用串流做校正**：min/max observer 與切塊方式無關，最後得到的 qparams 與 offline 相同。moving-average 與 histogram observer，以及 observer 仍啟用的 FakeQuantize，都與切塊方式有關，會被拒絕。`streamize()` 在自己的 shape probe 之後會還原所有 buffer，所以它自己不會去校正 observer。
* **整數 state**（預設，`int_state=True`）：輸入是 `dequantize` 的 FIFO / delay line 改存 int8 幀、concat 之後才 decode — keeping buffer 降為四分之一，輸出逐 bit 相同，每個 conv 又直接讀 `dequantize` 的輸出。
* QAT（`prepare_qat_pt2e`）：訓練完後以 `move_exported_model_to_eval` 與 `apply(disable_observer)` 讓每個 FakeQuantize 固定下來，graph 即可串流；它的 `convert_pt2e` graph（有無 `use_reference_representation=True` 皆可）也可以。串流 graph 仍保留 q/dq node；要 lower 時請用下面的 steady-state graph。
* torch.export 會把大小為 1 的軸 specialize：要讓 batch 軸保持動態，範例的 batch 至少給 2。

`examples/pt2e_crnn.py` 以 `examples/crnn.py` 的 CRNN 跑完整個流程（需要 `pt2e` extra：`uv pip install --python .venv/bin/python -e ".[pt2e]"`）。ATen / 量化的 handler 在 `streamization/registry/handlers/aten.py` 與 `quant.py`；細節見 `docs/pt2e.md`。

真實模型 — `examples/gtcrn_pt2e.py`：GTCRN 與它的 VoiceBank-DEMAND checkpoint，用 ExecuTorch 的 `XNNPACKQuantizer` 量化（PTQ 與 QAT），以一個 STFT 幀為單位串流，在 824 對測試集上評分：

| 模型 | PESQ | STOI | SI-SNR (dB) |
|---|---|---|---|
| float（論文：2.87 / 0.940 / 18.83） | 2.872 | 0.9404 | 18.81 |
| PTQ int8，offline = 串流 | 1.479 | 0.8374 | 9.38 |
| QAT int8，offline = 串流 | 1.646 | 0.8972 | 10.96 |
| PTQ mixed，offline / 串流 | 2.439 / 2.440 | 0.9256 | 18.11 |
| QAT mixed，offline = 串流 | 2.759 | 0.9324 | 18.48 |

「mixed」把線性頻譜的輸入 / 輸出階段與 encoder 前幾層留在 float：全 int8 裝不下頻譜的動態範圍。每個串流模型的分數都與它的 offline 模型相同；逐波形看，q/dq 圖裡以 float 計算的 conv 偶爾會讓某個 quantize 捨入到不同的值（docs/pt2e.md，"A real model"）。在 XNNPACK 上，把暖機呼叫也 lower（`static_warmup=True`）後，串流結果與 XNNPACK 上的 offline 模型逐 bit 相同：int8 與 mixed 都是 640 / 640 幀（`examples/gtcrn_xnnpack.py`）。

### Steady-state graph 與 lower 到整數 backend

`forward_gm` 在執行期計算每個長度，因為暖機期間 FIFO 還在填。暖機之後、hop 為 `min_hop` 的倍數時，每個 shape 都固定，`export_steady` 就把 graph 特化到這個狀態：

```python
steady = result.export_steady(hop=4)             # 長度摺成常數，移除 no-op 的 narrow / pad
ep = steady.export()                             # 靜態的 ExportedProgram：交給任何 PT2E backend
lowered = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])     # ExecuTorch + XNNPACK
runner = SteadyRunner(result, steady, program=on_device)   # 暖機與 flush 走 eager，之後 steady 呼叫在裝置上

steady = result.export_steady(hop=4, static_warmup=True)  # 另外每個暖機呼叫一個靜態 graph（steady.warmup）
runner = SteadyRunner(result, steady, program=on_device, warmup_programs=warmup_on_device)   # 每次呼叫都在裝置上
```

* steady graph 以相同的值跑相同的 op，所以串流結果逐 bit 相同；steady 時為空的 state 會移出它的 signature（`steady.state_names`）。
* 對量化 graph 而言，關鍵是移除 no-op：每個 conv 後的 `narrow` 與前面補 0 的 `pad`，原本把 backend 會融合的 `dequantize -> conv -> quantize` pattern 全部遮住；steady graph 裡的數量與 offline graph 相同。
* 以 ExecuTorch + XNNPACK lower（`executorch` extra，`tests/test_lowering.py`）時，每個 conv 都在整數 delegate 裡執行；從暖機之後一個 receptive field 起，串流結果與 lower 到同一 backend 的 offline 模型逐 bit 相同（暖機呼叫跑的是 q/dq graph，捨入可能和 backend 差一個量化步階，FIFO 會把那些幀保留這麼久 — RNN 則是無限久）。使用 `static_warmup=True` 時，暖機呼叫也是靜態 graph、在 backend 上執行：串流結果從第一幀起就與 lower 後的 offline 模型相同（TCN、residual、含 GRU 的 CRNN、sub-pixel encoder-decoder）。`examples/pt2e_xnnpack.py` 在一個 TCN 與一個 encoder-decoder 上跑完整流程。
* Transposed conv：原樣串流時，它是不含 bias 的 conv 加上 float 的 overlap-add（累加進 tail），沒有量化 kernel 能算這個。它的 **sub-pixel** 形式是同一個函數但沒有 overlap-add — 一個 `s·Cout` channel 的 conv、沿時間交錯 `s` 個相位、再做固定裁切（`streamization/rewrite.py`）— 所以 state 是 int8 的輸入 FIFO，backend 也能融合。完全等價（在 k / s / d / p / output_padding / groups 全網格、1d 與 2d 上 float64 誤差 1e-15），`min_hop`、lookahead 與輸出 rate 不變，含 pretrained Demucs dns48。
  * **預設：** 對 `convert_pt2e` 的 graph 呼叫 `streamize` 時，每個*已量化*的 transposed conv 都以 sub-pixel 形式串流：int8 weight 只重新排列、scale 依相位重複、後面的 `relu` / `quantize` 移到交錯之前 — 整數運算相同，所以串流結果等於你做出的量化模型，在 XNNPACK 上也與該模型 lower 後逐 bit 相同。float 的 transposed conv 維持原樣。`streamize(..., subpixel_convtranspose=False)` 可關閉，`True` 則連 float 的也改寫。
  * 另一種做法是 `export_for_streaming(..., subpixel_convtranspose=True)`，在 `prepare_pt2e` **之前**改寫，quantizer 看到的是一般 conv 並自己決定粒度：per-tensor weight 得到同一個模型，per-channel 則每個（相位, channel）一個 scale — 一個略有不同、更細的模型。
  * 範例中的 encoder-decoder：原樣時 4 個 conv 只有 2 個可融合，兩種改寫都是 4 / 4。代價：每個輸入幀 `s·(⌊d(k-1)/s⌋+1)` 個 tap（原本 `k`）— `k` 為 `s` 的倍數（且 `d` 與 `s` 互質）時相同，否則會發出 `SubpixelCostWarning` 說明多多少與原因。
* 限制：hop 與 batch 固定；flush 仍走 eager（暖機也是，除非 `static_warmup=True`）。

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

`model_zoo/` 有 99 個模型（conv、pool、residual、layout、RNN、transposed conv / upsample、語音風格的組合模型、pre-trained Demucs 與 GTCRN adapter、下面 receptive-field 驗證用的影像 backbone，以及必須被拒絕的模型）。`tests/test_model_zoo.py` 用多種 hop（1、最小、倍數、非倍數、隨機切塊）串流每一個模型，並檢查與 offline 模型 `allclose` 且長度完全一致；端到端的逐步示範見 `examples/crnn.py`。

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings
.venv/bin/python examples/crnn.py
.venv/bin/python examples/demucs_dns48.py   # 需要安裝章節的選用套件，以及下載權重 / 音檔的網路
.venv/bin/python examples/gtcrn_dns3.py     # 需要下載 GTCRN 程式碼 / checkpoint 與音檔的網路
.venv/bin/python examples/gtcrn_pt2e.py     # 在 VoiceBank-DEMAND 上做 PTQ / QAT，比較 offline 與串流（約一小時）
.venv/bin/python examples/gtcrn_xnnpack.py  # 同樣的 int8 模型在 XNNPACK 上，串流與 offline 逐 bit 比較（約 55 分鐘）
.venv/bin/python examples/rf_backbones.py
```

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
* export 出來的 graph：只支援 pre-dispatch 形式（`ep.module()`，也就是 PT2E 用的），不支援 `run_decompositions()`；時間軸必須以動態方式 export。
* receptive-field 的區間界限在整數 stride 的路徑上是緊的，跨分數 rate 時是超集合。

## Roadmap / TODO

* ~~**靜態 shape 的 steady-state graph**~~（已完成：`export_steady`，見上），~~以及靜態的暖機 graph~~（已完成：`static_warmup=True`，串流結果從第一幀起就與 lower 後的 offline 模型相同）。待辦：靜態的 flush graph。
* linear / bilinear interpolation、`ceil_mode` pooling、reflect / replicate / circular padding。
* 帶 KV cache 的 block-wise / causal attention（目前拒絕）。
* 對摺進 batch 維的幀做 conv / pool（沿頻率的逐幀 CNN）：和摺疊的 RNN 一樣是逐幀的，但目前會被拒絕，因為 window handler 只在空間軸上找時間。
* 多個帶時間軸的輸入；模型帶常數 `h0` 時允許 `init_state` 用不同的 batch 大小。
* 跨分數 rate 路徑的精確（非區間）receptive-field 集合。
* ~~**PT2E 量化**~~（已完成，見上）。相關的待辦：
  * ~~**整數 state**~~（已完成：由 `dequantize` 餵入的 FIFO / delay line 改存 int8 幀，bytes 為四分之一，輸出逐 bit 相同）。尚待處理：把 `dequantize` 往下推過與它精確可交換的 op（`relu`、layout op、常數 `pad`、max pooling），讓沒有標註這些 op 的 quantizer 也能用上。
  * **window 統計量**：在 `W` 幀的有限 window 上計算的 observer 或動態量化 scale，本身就是一個 window op — sliding 為 `WINDOW(k=W, s=1)`、block-wise 為 `WINDOW(k=W, s=W)` — 所以 receptive field、lookahead 與 state 都能由現有公式得出。running 統計量（moving-average observer）則是因果的遞迴 state，和 RNN 一樣（`a = -inf`）。兩者目前都會被拒絕。
  * **eager 的 torchao 量化**：經 `quantize_()` 轉換、帶 `AffineQuantizedTensor` 權重的模組（不是 PT2E graph）— 串流 wrapper（`StreamConv` 等）得改成重用量化後的權重。
  * `run_decompositions()` 之後的 graph（core ATen：`aten.convolution`、`_native_batch_norm_legit_no_training`）。
