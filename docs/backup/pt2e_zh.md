# 串流化 export / PT2E 量化後的 graph

English version: [pt2e.md](pt2e.md)

狀態：對 `torch.export` 從 `ep.module()` 回傳的 pre-dispatch graph **已支援** — 這也正是 `prepare_pt2e` / `convert_pt2e` 輸入與輸出的形式。實測環境為 torch 2.13 + torchao 0.18 + ExecuTorch（`pt2e` 與 `executorch` extra）。

```python
from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e
from streamization import export_for_streaming, streamize

gm = export_for_streaming(model.eval(), x, time_dim=-1)   # 時間軸與 batch 軸都用 Dim.AUTO
prepared = prepare_pt2e(gm, quantizer)
...                                                       # 校正：offline 或用串流資料
result = streamize(convert_pt2e(prepared), x)             # q/dq op 是 pointwise；conv FIFO、RNN state 照常

steady = result.export_steady(hop=4, static_warmup=True)  # 給 backend 的靜態 graph（見「Lower 到 backend」）
```

`streamize()` 也可以直接吃 `ExportedProgram`（它會呼叫 `ep.module(check_guards=False)`），以及帶著 guard 的一般 `ep.module()` graph。

重點整理：

* **Export。** streamize 支援的每一類 op 都處理了它的 ATen 形式；export 的鷹架（執行期 shape guard、`aten._assert_*`、pytree codegen、dead node）會在副本上移除。RNN 以 `streamization::` op 匯出，長度保持動態（[RNN 保持動態長度](#rnn-保持動態長度)）。
* **量化。** 靜態量化沿時間是 pointwise；串流結果的驗證基準是*量化後的* offline 模型（[量化](#量化)）。可以用串流資料校正（[Observer 與串流校正](#observer-與串流校正)）；QAT graph 訓練完即可串流（[QAT 與步驟順序](#qat-與步驟順序)）。
* **整數 state。** 由 `dequantize` 餵入的 FIFO 改存 int8 幀：記憶體四分之一，輸出相同（[整數 state](#整數-state)）。
* **Lower。** `export_steady` 把串流凍結成 backend 可 lower 的靜態 graph；在 XNNPACK 上，串流結果與 lower 後的 offline 模型逐 bit 相同（[Lower 到 backend 的 steady-state graph](#lower-到-backend-的-steady-state-graph)）。
* **Transposed conv** 會改寫成 sub-pixel 形式，因此能像一般 conv 一樣量化、融合（[Transposed conv 的 sub-pixel 改寫](#transposed-conv-的-sub-pixel-改寫)）。
* **真實模型**：GTCRN 在 VoiceBank-DEMAND 上做 PTQ / QAT、串流，並在 XNNPACK 上逐 bit 相同（[真實模型 GTCRN 與 VoiceBank-DEMAND](#真實模型-gtcrn-與-voicebank-demand)）。

## Export 帶來的改變

| export 後的 graph | 在哪裡處理 |
|---|---|
| `node.target` 是 `OpOverload`（`aten.conv1d.default`） | `registry/handlers/aten.py`：Python API 的 handler 以同名 ATen packet 的每個 overload 再註冊一次。function table 以 target 為 key，所以不需要新的 dispatch。 |
| 引數依 schema 順序以位置傳入，預設值省略 | 原樣重用的 op，schema 順序都與 Python API 相同；不同的有自己的 handler（`constant_pad_nd`、`upsample_nearest*.vec`、`batch_norm`、`prelu`） |
| conv 的 stride / padding 是 list，`'same'` 另有 `.padding` overload | `_conv_fn(nd, fn=F.convNd)`：recipe 發出 `F.conv*`，兩種都吃 |
| tensor 的 `getitem` 變成每一維一個 `aten.slice.Tensor`，`INT64_MAX` 表示「到結尾」；`x[..., i]` 變成 `aten.select.int` | `_slice`（LAYOUT / CROP_HEAD / CROP_TAIL）、`_select` |
| 空的 `dim` list 表示「對所有維度做 reduction」（`aten.amax(x, [])`） | `_dim_op` 把 `[]` 讀成 `None`，因此沿時間的 reduction 會被拒絕 |
| `x.size(t)` 變成 `aten.sym_size.int`，使用它的是 `aten.view` / `aten.reshape` / `aten.expand` | `shape._size` / `shape._view`，以及 `axis.py` 的動態長度白名單 |
| `nn.LSTM` 變成 `aten.lstm.input(x, [h0, c0], params, ...)`，輸出是扁平的 `(out, h, c)`；省略的 `hx` 變成 `aten.zeros(...)` | `recurrent._rnn_fn`（`flat_outputs`）、`builder.emit_rnn` 的 functional 分支、`analysis` 裡的 state shape |
| ……但序列長度被寫死、權重被匯出成常數副本，所以 `export_for_streaming` 把每個 `nn.GRU / LSTM / RNN` 匯出成同 schema 的 `streamization::` op（見下） | `rnn_ops.py`；兩者都由同一個 `_rnn_fn` 處理 |
| `_guards_fn` call_module、`aten._assert_*` node、dead node、pytree codegen | `export.normalize_exported`，由 `streamize()` 在副本上先執行；dead node 要等 `inplace.out_of_place` 看過沒有使用者的寫入之後才刪 |
| 除了 observer 之外沒有 `call_module` / `call_method` | 不需處理：functional handler 本來就有 |

`normalize_exported` 有兩件事必須做對：

* **guard。** `ep.module()` 會在執行期檢查 export 時的輸入 shape — 即使是動態維度也會檢查下限 — 而串流的 chunk 比其中任何一個都短。它是一個 `GuardsFn` 型別、標記為 `_is_impure` 的 `call_module`，dead-code elimination 會保留它，所以要明確刪掉。
* **輸出結構。** pytree codegen 回傳 `tree_unflatten(outputs)`，所以 export 出來的模組回傳單一 tensor，graph 的 output node 卻是 1-tuple。builder 寫的是一般的 graph，所以依 `out_spec` 重建 output node，讓兩個 graph 回傳相同的結構。

## RNN 保持動態長度

torch.export（torch 2.13，strict 或非 strict 都一樣）在 trace 時會讓 `aten.gru.input` / `aten.lstm.input` 走 CompositeImplicitAutograd decomposition — 即使是 pre-dispatch export，functionalization 也會分解它們 — 而這個 decomposition 會把遞迴逐幀展開。序列長度因此被特化成範例的長度，所有由它推出的大小都變成常數：輸入 placeholder，以及 RNN 之後任何 `reshape(B * T, ...)`。這樣的 graph 無法在其他長度執行，第二次 shape probe 和串流都用不了。（Python meta kernel 幫不上忙：對 core 中有 CompositeImplicitAutograd kernel 的 op，torch 拒絕註冊 meta kernel；替換 decomposition table 的條目也碰不到 functionalization 那條路徑。）export 還會把 `nn.RNNBase._flat_weights`（一個快取的 list）匯出成參數的常數*副本*，於是 QAT graph 永遠更新不到 RNN 的權重。

因此 `export_for_streaming` 在 `rnn_ops.opaque_rnns(model)` 之內做 export，它把每個 RNN 模組的 forward 換成呼叫 `streamization::gru` / `lstm` / `rnn_tanh` / `rnn_relu` 的版本：

* schema 與 ATen op 相同，所以 registry 用 `recurrent._rnn_fn` 同時處理兩者，builder 也以相同方式發出；
* kernel 就是 ATen op；fake kernel 只計算輸出 shape，所以長度保持 symbolic；
* backward 在 autograd 下重跑 ATen op，所以 `prepare_qat_pt2e` 的 graph 能透過它訓練，梯度與 nn.RNNBase 相同（`tests/test_rnn_ops.py`：GRU / LSTM / RNN，單向與雙向）；
* 權重依參數名稱讀取，所以用的是參數本身，而不是副本；
* 省略的 `hx` 變成 `aten.zeros(layers * dirs, batch, hidden)`，與 export 的寫法相同。

backend 不認得這些自訂 op。`SteadyGraph.export()` 會把它們轉回 ATen op（`rnn_ops_to_aten`）— shape 固定時，export 特化長度也不會損失什麼。要 lower *offline* graph，請自己做同樣的事：`torch.export.export(rnn_ops_to_aten(copy.deepcopy(q)), (x,))`。

這也修好了 zoo 唯一的 export xfail（`enhancement_encoder_decoder`：它 `nn.GRU` 之後的 reshape 原本被寫死成 `40`）。

逐幀 RNN — batch 維裡摺進了時間軸的 RNN，也就是 dual-path RNN 的 intra-frame 路徑 — 的零 h0，其大小是 export 依摺疊長度寫下的，而這個長度來自 graph 的*輸入*。如果前面有帶 lookahead 的 window，RNN 自己的輸入每次呼叫的幀數會比較少，所以 builder 會依它實際拿到的輸入重新決定 h0 的大小（`builder.emit_framewise_rnn`）。

## 量化

`convert_pt2e` 之後，靜態量化的 graph 是 ATen 加上 `torch.ops.quantized_decomposed` 的 quantize / dequantize 對，其 scale 與 zero point 都是常數；權重是 `dequantize_per_channel`（CONST）後面的 `get_attr` int8 tensor。因此：

| op | 規則 |
|---|---|
| `quantize_per_tensor` / `dequantize_per_tensor`（所有 overload） | pointwise |
| `quantize_per_channel` / `dequantize_per_channel` | pointwise，除非 `axis` 是時間軸 |
| `quantize_per_token` / `dequantize_per_token` / `choose_qparams_per_token*` | 對最後一維做統計：時間軸不是最後一維時為 pointwise |
| `choose_qparams.tensor`（動態 per-tensor） | **拒絕**：對整個 tensor（含時間）取 min/max |
| torchao 的 `quantize_affine` / `dequantize_affine` / `choose_qparams_affine` | 沿時間的 `block_size` 為 1 時為 pointwise |
| `*_per_channel_group` | 只用於權重 |

串流結果的驗證基準是**量化後的** offline 模型：量化後的 graph 與 float 的是不同的函數，串流必須連捨入都重現它。捨入會把最後一位的差異放大成整個量化步階，所以風險在於「對 chunk 做的 conv」和「對整段序列做的 conv」捨入不同；在全部 71 個量化 zoo 模型上，看到的最大差異是 1e-6，大多數完全為 0。

## Observer 與串流校正

prepared graph（`prepare_pt2e`）含有 observer 模組。observer 的 forward 是恆等函數，所以唯一的問題是它記錄的統計量是否與序列的切法有關：

* `MinMaxObserver`、`PerChannelMinMaxObserver`（channel 軸不是時間）、placeholder / no-op / fixed-qparams observer：**與切塊無關**。min 與 max 可結合，空 chunk 會略過，所以把串流資料餵給 `streamize(prepared)`，最後得到的 qparams 與 offline 相同（精確到觀察到的值的最後一位 — 分塊的 conv 捨入可能不同），`convert_pt2e` 也得到同一個模型。串流 graph 與 `prepared` 共用 observer 模組，所以校正結果正好落在 `convert_pt2e` 讀取的地方。
* `MovingAverage*Observer`（每次呼叫權重相同）、`HistogramObserver`（範圍變大時重新分 bin）、`RecordingObserver`：**拒絕**。
* `FakeQuantize`（QAT）：observer 啟用時，每個 chunk 會以目前為止看到的 scale 做 fake-quant — **拒絕**；`disable_observer` 之後它是固定的 fake-quant，屬於 pointwise。

`streamize()` 自己會執行 graph 好幾次（三次 shape probe 與一次 working-buffer 量測），這會用 probe 的輸入去校正 observer；所以它事後會還原所有 buffer。

torch.ao 與 torchao 各自定義 observer 類別，torchao 的是複製品，不是子類別。handler 以 base class 名稱比對兩者（`quant.py` 的 `QuantObserver` / `QuantFakeQuantize`），所以 import streamization 永遠不會 import torchao。

## QAT 與步驟順序

`prepare_qat_pt2e` 插入 `FusedMovingAvgObsFakeQuantize` 模組，並且是在 train mode 下 export，所以 graph 也保留了 BatchNorm 的 `num_batches_tracked.add_(1)`。訓練之後：

| graph | 能串流化嗎？ |
|---|---|
| QAT graph，observer 仍啟用 | 不能 — 每個 chunk 會以目前為止看到的 scale 做 fake-quant |
| `move_exported_model_to_eval` + `apply(disable_observer)` 之後的 QAT graph | 可以：每個 FakeQuantize 都是固定的 fake-quant（pointwise）；對 buffer 的 `add_` 是 CONST op |
| 它的 `convert_pt2e(...)` | 可以：q/dq 的 qparams 是常數，BatchNorm 已折進 conv |
| `convert_pt2e(..., use_reference_representation=True)` | 可以：q/dq 展開成 `round` / `clamp` / `to(int8)` / 整數運算，全是 pointwise |

三者串流後與各自的 offline graph 誤差都是 0（`test_qat_graph_streams_after_training`）。

建議的順序是：在 float 的 offline 模型上 prepare（observer 或 fake-quant）→ 校正或微調 → `convert_pt2e` → `streamize`。在 `convert_pt2e` 之前串流化也可以，但只對用串流資料校正（PTQ、min/max observer）有用；得到的是串流的*校正* graph，不是可部署的 graph。

無論哪種方式，串流 graph 都保留 q/dq node：它複製 offline graph 的每個 op，只在 temporal op 周圍加上 buffering。`convert_pt2e` 的輸出是參考用的量化形式 — q/dq 對之間用 float 計算 — 它的串流 graph 也是。要得到整數 kernel 是 backend 的工作；lowering 會比對 `dequantize -> conv -> quantize` pattern，而整數 state（下一節）與 steady-state graph（再下一節）會把這個 pattern 重新湊齊。

## 整數 state

FIFO、SYNC delay line 或 crop hold 只是存下輸入幀再交回去。如果這些幀直接來自 qparams 為常數的 `dequantize`，state 就改存 dequantize 的*整數*輸入，builder 再對 buffer 重新發出 dequantize：

```
cat([fifo_f32, dequantize(q)]) -> pad -> conv          # int_state=False
dequantize(pad(cat([fifo_int8, q]))) -> conv           # int_state=True（預設）
```

dequantize 是逐元素運算，所以 `dq(cat(a, b)) == cat(dq(a), dq(b))` 逐 bit 成立：conv 看到的值相同，全部 71 個量化 zoo 模型開關這個選項的串流結果都相同。int8 的 state 只佔四分之一的 bytes，而且 dequantize 又直接餵給 conv；chunk 自己的 dequantize 若沒有其他使用者就會被刪掉。

FIFO 起始的 padding（以及 flush 時補上的）必須在整數域中存在（`registry/handlers/quant.py` 的 `Decoder.encode`）：

| float padding | 整數 padding |
|---|---|
| `0.0`（conv、avg pool、`F.pad` 預設） | zero point：`(zp - zp) * s == 0` 精確成立 |
| `-inf`（MaxPool） | `quant_min`：decode 後不大於任何真實幀，且 `pad <= k/2` 保證每個 window 內都有真實幀，所以 max 不變 |
| 其他常數 `v`（`F.pad(value=v)`） | 若 dequantize 在 float32 下能把 `zp + round(v / s)` 精確還原成 `v` 就用它；否則 state 維持 float |

它適用於 `quantized_decomposed.dequantize_per_tensor`（所有 overload），以及每個 channel 的 zero point 都相同的 `dequantize_per_channel`（一個 padding 整數必須在每個 channel 都 decode 成 padding 值）。被 buffer 的輸入是其他東西時則不適用 — quantizer 留成 float 的 `relu`、graph 的輸入、CONVT 的 tail（輸出的累加）或 RNN state。用會標註 relu 與 pooling 的 backend quantizer（XNNPACK）時，這種情況幾乎不存在：整個 zoo 的 153 410 bytes steady state 中，有 153 000 bytes 直接來自 dequantize。`streamize(..., int_state=False)` 可關閉。

## Lower 到 backend 的 steady-state graph

整數 state 讓 `dequantize` 又緊貼在 conv 前面，但 `forward_gm` 仍為了暖機把每個 temporal op 包起來：dequantize 前面一個把短 buffer 補長的 `pad`，conv 後面一個只保留前 `n_out` 幀的 `narrow`。原樣 export 的話，連一個 `dequantize -> conv [-> relu] -> quantize` pattern 都不剩。在 steady state — `W` 次暖機呼叫之後、hop 為 `min_hop` 的倍數時 — pad 補的是零幀、narrow 保留所有幀，所以 `result.export_steady(hop)`（`streamization/steady.py`）會把它們刪掉，把每個長度摺成常數，並移除為空的 state：

```python
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.runtime import Runtime

steady = result.export_steady(hop=4)
lowered = to_edge_transform_and_lower(steady.export(), partitioner=[XnnpackPartitioner()])
program = Runtime.get().load_program(lowered.to_executorch().buffer)
method = program.load_method("forward")                 # program 要和 method 活得一樣久
runner = SteadyRunner(result, steady, program=lambda *a: tuple(method.execute(list(a))))
y = runner.run(x)                                       # W 次 eager 呼叫，接著 XNNPACK，最後 eager flush

# 每次呼叫都在 XNNPACK 上：每個暖機呼叫再多一個靜態 graph（與 lower 後的 program）
steady = result.export_steady(hop=4, static_warmup=True)
warm = [lower(w.export()) for w in steady.warmup]      # `lower`：把上面三行寫成一個函數
runner = SteadyRunner(result, steady, program=lower(steady.export()), warmup_programs=warm)
```

實測結果（`tests/test_steady.py`、`tests/test_lowering.py`、`examples/pt2e_xnnpack.py`）：

| | 結果 |
|---|---|
| steady graph vs `forward_gm`（每個非報錯的 zoo 模型，float64） | steady 呼叫逐 bit 相同；含 flush 時差 1e-16（state 在 eager 裡是複本、在這裡是 view，所以 flush 的 kernel 捨入不同） |
| 可融合的量化 conv，類 backend 的 quantizer | offline 4 / 4 / 14 / 17；export 出來的 `forward_gm` 是 0；steady graph 4 / 4 / 14 / 17 |
| XNNPACK | 每個 conv 都在 delegate 裡；state 的 int8 `cat` / `slice_copy` 在外面執行，每個 conv 一個 partition |
| XNNPACK 串流 vs XNNPACK 上的 offline 模型 | 暖機後一個 receptive field 起逐 bit 相同；`static_warmup=True` 時從第一幀起 |
| XNNPACK 串流 vs q/dq 參考 graph | 約 1-5 % 的值最多差一個輸出量化步階：backend 的整數捨入 |

「一個 receptive field」的前提來自暖機：暖機呼叫在 q/dq graph 上 eager 執行，捨入可能和 XNNPACK 差一個步階，而 FIFO 會一直保留那些幀，直到它們離開 receptive field — RNN 則會永遠保留。`export_steady(..., static_warmup=True)` 解決了這一點：每個暖機呼叫都是凍結在該次呼叫之前 state 的 `forward_gm`（`steady.WarmupGraph`），該次呼叫時為空的 state 從輸入移除，所有 state 都保留在輸出（暖機呼叫會把它們填滿）。`SteadyRunner(..., warmup_programs=...)` 執行這些 graph，所以串流的每一次呼叫都由 backend 執行。`tests/test_lowering.py` 從第一幀起檢查結果（TCN、residual、含 GRU 的 CRNN、sub-pixel encoder-decoder）。有兩個 zoo 模型連 offline 都 lower 不了：`tasnet_like_separator`（XNNPACK：「Attempting to convert non-NHWC compatible node to NHWC」）與 `unet_convt`（program 載入失敗，「error 0x1」）。

## Transposed conv 的 sub-pixel 改寫

原樣串流時，transposed conv 是一個不含 bias 的 conv 加上累加進 tail 的 float overlap-add：chunk 邊界上的幀是兩次呼叫的和，沒有量化 kernel 會這樣算。`export_for_streaming(..., subpixel_convtranspose=True)`（或在 `prepare_pt2e` 之前呼叫 `rewrite.subpixel_convtranspose(model)`）把每一個都換成等價的 sub-pixel 形式。在每個空間軸上，當 `r = (m·d) mod s` 時，輸出幀 `o + p = t·s + r` 從輸入 `t - ⌊m·d/s⌋` 拿到第 `m` 個 tap，所以相位 `r` 就是對輸入做的一般 conv：

```
ConvTranspose(Cin, Cout, k, s, p, op, d, groups)
  = conv(Cin -> s·Cout, kernel ⌊d(k-1)/s⌋+1, padding R) -> 沿該軸交錯 s 個相位
    -> 開頭裁掉 p + (R-Q)·s，結尾裁掉 s(R+1) + p - d(k-1) - 1 - op
```

其中 `Q = ⌊d(k-1)/s⌋`、`R = ⌈(d(k-1)+1+op)/s⌉ - 1`。交錯是一個把時間軸與它內側的相位軸合併的 reshape；streamize 把它當成倍數 `s` 的 UPSAMPLE（`registry/handlers/shape.py:time_merge_factor`），裁切則當成 CROP_HEAD / CROP_TAIL。交錯一次只處理一個軸，所以 tensor 永遠不超過 6 維（XNNPACK 的上限）。

| | 結果 |
|---|---|
| 改寫 vs `ConvTranspose1d/2d`（k、s、d、p、op、groups 網格） | float64 ≤ 1e-15 |
| 13 個含 transposed conv 的 zoo 模型，含 pretrained Demucs dns48 | 串流結果 = 原模型；`min_hop`、lookahead、rate 不變；沒有 `tail` state |
| 量化（類 backend），steady graph | 每個 conv 都可融合，不剩任何 transposed conv |
| XNNPACK | `convt_basic`、`convt_big_padding`、`convt_dilated_groups`、`convt2d_time_w/h`、`autoencoder_pool_convt`：串流 = lower 後的 offline，一個 receptive field 之後逐 bit 相同 |

代價：

* **計算量。** 每個輸入幀 `s·(Q+1)` 個 tap，原本是 `k`。dense conv 讓每個相位都用最長那個相位的 kernel；只有當 `k` 是 `s` 的倍數且 `d` 與 `s` 互質時（Demucs 的 k = 8、s = 4；k = 4、s = 2），各相位的 tap 數才相同。否則改寫會發出 `SubpixelCostWarning`，說明多出的量與原因：tap 數不等（k = 3、s = 2：+33 %），或 `d` 與 `s` 有公因數時某些相位完全沒有 tap（k = 3、s = 2、d = 2：+100 %，那些輸出幀只有 bias）。權重也以同樣比例變大，多出的部分是零。
* **量化。** 改寫本身不決定粒度，由 quantizer 決定。per-tensor 權重時，改寫後的 conv 是相同的值重新排列（加上零），所以 scale 與 int8 權重都相同：以 XNNPACK 的 quantizer 實測，qparams 相同、輸出差 1e-7 以內。per-channel 權重時，conv 有 `s·Cout` 個輸出 channel，每個（相位, channel）一個，所以每個相位有自己的 scale — 比 transposed conv 的 per-`Cout` scale 更細，因此是略有不同的模型（範例上差一個輸出步階）。要保留你量化出來的模型，請改在 `convert_pt2e` 之後改寫（下一節）。
* **記憶體。** float 時 keeping buffer 可能變大（輸入 FIFO 加上 crop hold 取代 tail；`convt_basic` 由 64 變 96 B，dns48 由 383 變 308 KB）；int8 時只有四分之一。

### 在 convert_pt2e 之後改寫（預設）

`streamize(q, x)` 預設會對 converted graph 的每個量化 transposed conv 做這件事（`subpixel_convtranspose=None`；`False` 保留 overlap-add，`True` 連 float 的 transposed conv 也改寫）；`rewrite.subpixel_convtranspose(q, only_quantized=True)` 是單獨的同一步驟。它辨識 `dequantize(int8 get_attr)` 形式的權重，並保持量化：

* int8 值只重新排列成 sub-pixel 的佈局；沒有任何相位使用的 tap 放 zero point（所以 dequantize 後是 0，非對稱權重也一樣）；
* per-channel 的 scale 與 zero point（每個 `Cout` 一個，沿 transposed conv 權重的第 1 軸）依相位沿 conv 權重的第 0 軸重複；per-tensor 的維持不變；
* transposed conv 之後的 `relu` / `quantize` 移到交錯之前，所以 graph 保留 `dequantize -> conv [-> relu] -> quantize`，交錯與裁切搬的是 int8 幀。兩者都與搬動幀可交換，所以數值完全不變。

因此改寫後的模型與量化的 transposed conv 做完全相同的整數運算，每個 activation 的 qparam 都沒動：驗證基準就是你量化出來的模型。

| | 結果 |
|---|---|
| zoo 的 transposed-conv 模型 × {per-tensor、per-channel} | activation qparams 不變；串流 = *原本的*量化模型；每個 conv 都可融合 |
| XNNPACK，per-tensor 與 per-channel（`tests/test_lowering.py`） | 改寫後的模型 = 原本的 `dq -> convT -> q` 模型，offline 逐 bit 相同；串流在一個 receptive field 之後與它相同 |
| `examples/pt2e_xnnpack.py`，per-channel | 在 `prepare_pt2e` 之前改寫：4 / 4 可融合，但是不同的模型；在 `convert_pt2e` 之後：4 / 4 可融合，且在 XNNPACK 上與原模型相同 |

該用哪一種：預設（`convert_pt2e` 之後）保留你量化出來的模型；在 `prepare_pt2e` 之前改寫則讓 quantizer 看到並校正一般的 conv，代價是權重 per-channel 時得到不同的模型。常數的 dequantize 會被 `torch.export` 與 symbolic tracing 摺掉，所以這條路徑需要 `convert_pt2e` 回傳的 graph 本身，而不是重新 export 後的。

`export_for_streaming` 也會把每個 1d max-pool 匯出成等價、高度為 1 的 2d max-pool（`rewrite.maxpool1d_as_2d`）：torch.export 會特化任何 `max_pool1d` 的時間長度（torch 2.13），改寫後的 graph 就會把它寫進交錯的大小裡。

## 真實模型 GTCRN 與 VoiceBank-DEMAND

`examples/gtcrn_pt2e.py` 把 GTCRN（ICASSP 2024；`model_zoo/pretrained_gtcrn.py`）與它官方的 VoiceBank-DEMAND checkpoint 跑過整條流程 — `export_for_streaming` → 以 ExecuTorch 的 `XNNPACKQuantizer`（int8、per-channel 權重）做 `prepare_pt2e` / `prepare_qat_pt2e` → 校正或微調 → `convert_pt2e` → `streamize` → 一次串流一個 STFT 幀（16 ms）— 並在 824 對測試資料上為每個模型評分（Hugging Face 上的 16 kHz 版本，`JacobLinCool/VoiceBank-DEMAND-16k`）。PTQ 用 200 句訓練語音校正；QAT 在一個訓練 shard（2314 對）上微調 600 步（batch 16、2 秒片段、GTCRN 自己的 loss）。在筆電 CPU 上約需一小時。

| 模型 | PESQ (wb) | STOI | SI-SNR (dB) |
|---|---|---|---|
| 論文 | 2.87 | 0.940 | 18.83 |
| 含噪輸入 | 1.971 | 0.9210 | 8.45 |
| float，官方 checkpoint | 2.872 | 0.9404 | 18.81 |
| PTQ int8 — offline / 串流 | 1.479 / 1.479 | 0.8374 / 0.8374 | 9.38 / 9.38 |
| PTQ mixed — offline / 串流 | 2.439 / 2.440 | 0.9256 / 0.9256 | 18.11 / 18.11 |
| QAT int8 — offline / 串流 | 1.646 / 1.646 | 0.8972 / 0.8972 | 10.96 / 10.96 |
| QAT mixed — offline / 串流 | **2.759 / 2.759** | 0.9324 / 0.9324 | 18.48 / 18.48 |

「mixed」把輸入特徵、ERB 頻帶合併 / 拆分、輸出 mask 與 encoder 前三層留在 float；其餘都是 int8。結果顯示：

* **float 那一列重現了論文**，含噪輸入那一列也與論文相同，所以資料與指標都是對的。
* **GTCRN 不能全部量化成 int8**，單靠 QAT 也救不回來。模型的輸入是*線性*的 |X|、Re、Im 頻譜，輸出則是把頻譜乘上一個 mask：每個 tensor 一個 int8 scale，裝不下語音頻譜在那裡的動態範圍。逐模組的敏感度測試（48 句）顯示損失集中在輸入端：decoder 與 dual-path RNN 量化後幾乎不掉分，encoder 前幾層則不行。mixed precision 加 QAT 最後只比 float 低 0.11 PESQ。
* **每個量化模型都能串流**（最小 hop 1 幀、lookahead 0、48 個 state 中 16-28 個是 int8、92-98 KiB），**而且分數與 offline 模型相同。** 逐波形比較，824 句中有 242-612 句逐 bit 相同；其餘的差異來自捨入翻轉（串流 vs offline 的 SNR 中位數 52-321 dB，最差 15-37 dB）。

這些翻轉是 q/dq 參考 graph 的性質，不是串流造成的。`convert_pt2e` 在 dequantize 與 quantize 之間用 float 計算每個 conv；對 1 幀 chunk 做的 conv 與對整段序列做的 conv 加總順序不同（oneDNN，約 1e-6），偶爾會讓某個值落到下一個 quantize 捨入邊界的另一側 — 差一個 int8 步階，之後由 GRU 一路帶下去。逐 node 比對串流與 offline graph 正好顯示這一點：第一個差異是 float conv 的 1e-6，下一個 node 是差 1 的 quantize。`use_reference_representation=True` 避免不了（它的 conv 仍然對縮放後的 float 值計算）；整數累加才能避免 — 整數值 tensor 的 conv 分塊後完全相同 — 而這正是 backend 的 int8 kernel 所做的。在檢查過的範例上，hop 為 4 幀以上時串流剛好逐 bit 相同；那是運氣，不是保證。

這個模型需要的兩件事，都不是 streamization 本身的問題：

* `prepare_pt2e` 的 conv-BN 融合（`torch.nn.utils.fusion.fuse_conv_bn_weights`，torch 2.13）把*分組* transposed conv 的 BN scale 當成只有一組來 reshape，在 GTCRN 的 `ConvTranspose2d(16, 16, groups=2)` 上會失敗。`pretrained_gtcrn.fold_batchnorms` 先把每個 BatchNorm 精確折進 conv（float64 下 4e-15）。
* `XNNPACKQuantizer.set_module_name(name, None)` 會 assert，所以範例移除 `nn_module_stack` 經過那些模組的每個 node 的 annotation，讓它們留在 float（`quantizer(..., float_modules)`）。

**在 XNNPACK 上，串流結果逐 bit 相同**（`examples/gtcrn_xnnpack.py`）。兩個 PTQ 模型各 lower 兩次：串流（hop 1 幀的 steady graph，加上它唯一的靜態暖機 graph；105-106 個 delegate）與 T = 32 幀的 offline graph（336 個 delegate；兩者的每個 conv 都在 delegate 裡）。20 句測試語音，取前 32 幀：

| 模型 | 暖機 | 32 幀全部相同的句數 | 相同的幀數 | 最大 \|串流 - offline\| |
|---|---|---|---|---|
| PTQ int8 | eager（PyTorch，q/dq graph） | 3 / 20 | 293 / 640 | 0.58 |
| PTQ int8 | static（XNNPACK） | **20 / 20** | **640 / 640** | **0** |
| PTQ mixed | eager（PyTorch，q/dq graph） | 2 / 20 | 117 / 640 | 0.63 |
| PTQ mixed | static（XNNPACK） | **20 / 20** | **640 / 640** | **0** |

作為尺度參考，XNNPACK 本身的整數捨入就讓 offline 模型與 q/dq graph 差到 1.43（int8）/ 0.70（mixed）（輸出峰值 5.6 / 11.8）。用預設的 eager 暖機時，在 q/dq graph 上跑的那一次呼叫寫進的 state — int8 FIFO 幀、GRU hidden state — 和 XNNPACK 的差了這樣一個步階，而 GTCRN 的 GRU 會永遠帶著它：conv 模型在「一個 receptive field」之後就會精確，但這裡那一刻永遠不會來。使用 `static_warmup=True` 時，每次呼叫都由 XNNPACK 執行，串流結果就是 lower 後的 offline 模型，連 float op（GRU、LayerNorm、mixed 模型的 float 層）也一樣。

lower offline graph 是最慢的部分：它把 GRU 沿全部 T 幀展開（這裡約 175 秒加上每幀 22 秒），所以比較只用 32 幀，而不是整句。

## 範例

| script | 內容 | extra / 時間 |
|---|---|---|
| `examples/pt2e_crnn.py` | `examples/crnn.py` 的 CRNN：export、*用串流資料*校正、convert、串流 int8 模型、steady graph | `pt2e`；數秒 |
| `examples/pt2e_xnnpack.py` | 一個 causal TCN 與一個 encoder-decoder（原樣 / 在 `convert_pt2e` 之前或之後做 sub-pixel）lower 到 XNNPACK | `pt2e`、`executorch`；數分鐘 |
| `examples/gtcrn_pt2e.py` | GTCRN 在 VoiceBank-DEMAND 上的 PTQ / QAT（int8 與 mixed），824 對測試資料以 offline 與串流評分 | `pt2e`、`executorch`、`gtcrn`；約一小時 |
| `examples/gtcrn_xnnpack.py` | GTCRN int8 / mixed 在 XNNPACK 上，串流 vs offline 逐 bit 比較，eager vs static 暖機 | `pt2e`、`executorch`、`gtcrn`；約 55 分鐘 |

ATen / 量化的 handler 在 `streamization/registry/handlers/aten.py` 與 `quant.py`，export 的輔助工具在 `streamization/export.py` 與 `rnn_ops.py`，steady-state graph 在 `streamization/steady.py`。

## 測試

* `tests/test_export.py`（只需 torch）：每個非報錯的 zoo 模型（74 個）以 *float64* export，並以一般的 float64 容差串流；每個報錯模型仍然報出它的錯誤；另外還有 ATen 引數形式與手工建立的 q/dq graph。以 float64 export、而不是事後轉換，這一點很重要：export 會把 dtype 寫進 graph（RNN 的零 `h0`）。
* `tests/test_rnn_ops.py`（只需 torch）：`streamization::` RNN op 讓 export 後的 GRU / LSTM / RNN（單向與雙向、兩種 layout）能在其他長度執行、數值與模組相同、以相同梯度訓練，並能轉回 ATen。`tests/test_pretrained_gtcrn.py` 串流 GTCRN export 後的 graph。
* `tests/test_pt2e.py`（torchao，`pt2e` extra）：每個可量化的 zoo 模型（71 個）走過 export → prepare → 校正 → convert → streamize，與量化的 offline 模型比對 — 在 float32 捨入誤差內一致，大多數完全相同；串流校正 vs offline 校正；observer 的拒絕情形。quantizer（`tests/pt2e_quantizer.py`）是測試自己寫的：torchao 的參考 quantizer 是私有的（`torchao.testing`），而且它的 GRU annotator 假設有明確的 `h0`。

## 限制

* 只支援 pre-dispatch graph。`run_decompositions()` 之後，conv 與 transposed conv 合併成 `aten.convolution`（第 6 個引數是 `transposed` 旗標），BatchNorm 變成回傳 tuple 的 `_native_batch_norm_legit_no_training`；兩者都還沒處理。
* 時間軸必須以動態方式 export。torch.export 會把長度寫死在 RNN 裡，`export_for_streaming` 以 `streamization::` RNN op 避開了這個問題（見上）；用其他方式 export 的 graph 仍有這個問題。大小為 1 的軸一定會被特化，所以要讓 batch 保持動態，範例的 batch 至少給 2。
* 含 `streamization::` RNN op 的 graph 要先經過 `rnn_ops_to_aten` 才能 lower（`SteadyGraph.export()` 會自動做；offline graph 要自己做）。
* q/dq 參考 graph 用 float 計算 conv，所以它的串流結果偶爾會在某個 quantize 捨入得和 offline graph 不同（見上面的 GTCRN）；要逐 bit 相同需要整數累加，也就是 backend — 而含 RNN 的模型還需要 `static_warmup=True`。
* 整數 state 需要 dequantize 直接餵給被 buffer 的 op；它不會被推過中間未量化的 `relu`、layout op 或 pad（見 Roadmap）。
* window 統計量 — 在有限幀數的 window 上計算的 observer 或動態 scale — 會被拒絕；它們本身會是一種 WINDOW op（見 Roadmap）。
* steady-state graph 的 hop 與 batch 固定；flush 一律 eager 執行，暖機也是，除非 `static_warmup=True`。

## Roadmap

* **靜態的 flush graph**，讓串流的結尾也能在 backend 上執行。
* **把 `dequantize` 往下推**，推過與它精確可交換的 op（`relu`、layout op、常數 `pad`、max pooling），讓 quantizer 把這些 op 留成 float 時，整數 state 也能適用。
* **window 統計量**：在 `W` 幀的有限 window 上計算的 observer 或動態量化 scale，本身就是一個 window op — sliding 為 `WINDOW(k=W, s=1)`、block-wise 為 `WINDOW(k=W, s=W)` — 所以它的 receptive field、lookahead 與 state 都能由現有公式得出。running 統計量（moving-average observer）則是因果的遞迴 state，和 RNN 一樣（`a = -inf`）。兩者目前都會被拒絕。
* **eager 的 torchao 量化**：經 `quantize_()` 轉換、帶 `AffineQuantizedTensor` 權重的模組（不是 PT2E graph）— 串流 wrapper（`StreamConv` 等）得改成重用量化後的權重。
* **`run_decompositions()` 之後的 graph**（core ATen：`aten.convolution`、`_native_batch_norm_legit_no_training`）。
