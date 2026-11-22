# Streamization：offline fx.GraphModule → streaming fx.GraphModule

> **狀態（2026-09-30）**：Step 1–18 全部完成（Step 1–10 為最初實作，11–18 見下方 **[新增]**）。
> 目前的測試數與 `model_zoo` 規模請以 `pytest --collect-only` 與 `len(model_zoo.ZOO)` 為準（本文件不再記數字，以免過期；
> 2026-08 時為 355 tests、85 個模型）。zoo 含真實 pre-trained 的 Demucs dns48 與 GTCRN，
> 其中含真實 pre-trained 的 Demucs dns48（facebookresearch/denoiser）並以真實含噪語音驗證。
> 本文件從「計畫」改寫為「目前實作狀態」，與原計畫不同的決定以 **[變更]** 標示。

## 背景 (Context)

目標：一個 Python package，輸入 **offline** 的序列模型 `torch.fx.GraphModule`，沿指定時間軸分析每個 node
（distill.pub《Computing Receptive Fields》推廣到任意 DAG 與分數 frame rate），輸出：

1. **streaming** `GraphModule`：`forward(x_chunk, *states) -> (y_chunk, *new_states)`，
   外加 `flush(x_last, *states) -> (y_tail, *residual_states)` 處理串流結尾（每層各自注入自己的 right padding）。
2. **分析報告**：每個 node 的 receptive field `[a, b]`、累積 stride `S` / rate、左右 padding、lookahead、
   **keeping buffer**（state 記憶體，steady 與 warm-up 最大值）、**working buffer**（一次呼叫中 live tensor 的峰值 bytes）、
   **最小 hop** `H`，以及 **[新增]** 多輸入 node 的分支對齊資訊（各分支 RF centre 與插入的 delay 幀數）。

已定案的決策（皆已實作）：
- **Exact FIFO 語意**：每個 temporal node 保留 input FIFO，初始內容 = 該層 left padding（conv/avgpool/pad 為 0，MaxPool 為 -inf）；
  warm-up 期間可能少吐或不吐 frame；`concat(串流輸出) + flush` 與 offline `allclose(rtol=1e-5, atol=1e-6)`，且與切塊方式無關。
- **Functional** 介面 + `init_state()` + `StreamRunner`。
- **flush** 提供。
- **op 範圍**：pointwise、Conv1d/2d、Max/AvgPool1d/2d、Linear、activation、layout ops、多輸入 op 分支對齊、RNN/GRU/LSTM、
  ConvTranspose1d/2d、Upsample/interpolate（nearest、整數倍）；其餘以 `UnsupportedOpError` / `AxisTrackingError` 指名 node 拒絕。
- **`model_zoo/`**：多種模型、每個都納入等價性驗證。

環境：專案內 uv `.venv`（Python 3.10 + torch 2.13.0、numpy、pytest 9、soundfile、`denoiser`(--no-deps)）；
套件以 `uv pip install --python .venv/bin/python -e ".[dev]"` 安裝（editable）。

## 套件結構（實際）

```
Streamization/
  pyproject.toml, README.md, PLAN.md, .gitignore
  streamization/          (~2,700 行)
    __init__.py     streamize(model, example_input, time_dim=-1, hop=None, batch_dim=0) -> StreamizeResult
    errors.py       StreamizationError, UnsupportedOpError(node, reason), AxisTrackingError, AlignmentError
    temporal.py     Kind, TemporalSpec, StateSpec, NodeInfo, StreamizeResult(init_state / runner)
    axis.py         ShapeProp 三次（L、2L、B+1）推論時間/batch 軸；classify_graph；一致性檢查
    registry/       tables.py 三張 handler 表 + recipe 表、priority band；core.py install_builtins /
                    extract / register_pointwise() / register_handler() / scoped()
      handlers/     (op, target / module type) -> TemporalSpec：context / helpers / names 加上
                    window / resample / recurrent / pointwise / shape 逐 op family；禁止 op 表
      recipes/      備妥的輸入 node -> 輸出 node：emit.py 的 EmitCtx 與 register_recipe()、
                    builtin.py 九個內建 recipe（RNN 沒有 recipe，留在 builder）
    analysis.py     S/a/b、最小 hop H、frame 數模擬 N_n(T)、sync 判定與 surplus、StateSpec 大小、sync_details()
    builder.py      _Builder(final: bool)：各 Kind 配方；thin wrapper modules（StreamConv/StreamPool/StreamConvT/FnConvT/AddBias）
    runner.py       StreamRunner(feed / flush / run / reset)、concat_outputs、verify_equivalence
    report.py       Report（to_table / to_dict）、measure_working_buffer（fx.Interpreter + storage 去重）
  model_zoo/  (初版 84 個模型；後續新增 cumulative / dbmif / norms_and_factories / pretrained_gtcrn / rf_backbones 等，現況見 `len(ZOO)`)
    __init__.py     ZooEntry(name, build, example_input, time_dim, tags, expect_error, batch_dim)、register()、by_name()、Seq
    conv.py(12) pool.py(6) residual.py(9) layout.py(9) rnn.py(10) upsample.py(12) speech.py(6) unsupported.py(20)
    pretrained_demucs.py(1)  Demucs dns48 adapter（SincUpsample2/SincDownsample2 conv 等價、DemucsStreamable、ZooUnavailable 保護）
  tests/  (351 tests)
    conftest.py     assert_streams_equal(model, x, time_dim, hops, batch_dim)：hops {1, H, 2H, H+1, L/3, L} + 兩組隨機切塊
    helpers.py      classify()
    test_smoke / test_registry / test_axis / test_analysis / test_window / test_sync / test_rnn
    test_convtranspose（k,s,p,op,d 全網格）/ test_upsample / test_report / test_model_zoo / test_fuzz（24 seeds 隨機 DAG）
    test_pretrained_demucs_dns48  resample 等價、adapter == 原始 Demucs.forward、dns48 串流等價（無 denoiser / 權重時 skip）
  examples/crnn.py          端到端示範：trace → 報表 → 逐 chunk 串流 → 誤差
  examples/demucs_dns48.py  真實模型 + 真實音訊（VOiCES babble）：offline vs stream、latency、buffer、與官方 DemucsStreamer 對照
```

## 核心資料結構（`temporal.py`）

- `Kind`：`POINTWISE, LAYOUT, WINDOW, SYNC, RNN, CONVT, UPSAMPLE, CROP_HEAD, CROP_TAIL, CONST`
- `TemporalSpec`：`kind, time_dim, out_time_dim, k_eff (=d(k-1)+1), s, pl, pr, pad_value, f, p, op, crop, kernel_index, batch_first,
  recipe_args（給 emit 階段的參數 dict）, extra`；`k_fwd = max(k_eff, s)`。
  `extra` 常用鍵：`placeholder / outputs（tuple 輸出的 time dim 樹）/ final_state / dyn_time / shape_of / rewrite_time_size / rest_index / runs`。
- `StateSpec`：`name ("s{idx}_{node}_{role}"), owner, role ('fifo'|'sync'|'tail'|'drop'|'hold'|'h'|'c'), time_dim, shape（'T'/'B' 符號）, dtype,
  init_frames, init_value, steady_frames, max_frames, frame_numel, init_tensor（RNN 常數 h0）, example_batch`；`bytes_steady / bytes_max`。
- `NodeInfo`：`name, op, target, time_dim, shape, dtype, spec, batch_dim, S, a, b, counts, in/out_frames_per_call, needs_sync, sync_surplus, states, live_bytes_here`；
  屬性 `out_time_dim, rate, rf, lookahead`。
- `StreamizeResult`：`forward_gm, flush_gm, state_specs, hop, min_hop, analysis (Report), example_batch, time_dim, input_shape, input_dtype, batch_dim, output_time_dims`。

## 時間軸追蹤（`axis.py`）

- **[變更]** 第二次 ShapeProp 的長度是 **2L**（原計畫 L+7）：大累積 stride 時 +7 不足以改變輸出長度；且 U-Net 這類只在 hop 倍數長度合法的模型需要保留 L 的整除性。
- **[新增]** `length_step` 參數：只在 `L0 + k·P` 長度合法的模型（valid conv + skip，如 Demucs 的 P=256）2L 也不合法；可傳 `length_step=P`，
  否則自動以 2^a·3^b·5^c 的候選步長搜尋（第一個能跑的即採用並警告）。
- 每個 node「隨 L 變化的唯一一維」即時間軸；0 維變化 → CONST；>1 維變化 → `AxisTrackingError`（但延後到 registry handler 跑完，讓 attention 等能先報更精確的 `UnsupportedOpError`）。
- 第三次以 B+1 跑一次推論 batch 軸；失敗（hard-coded batch 或 unbatched 輸入）則警告並停用，`batch_dim=None` 可關閉。
- ShapeProp 以 `_Prop` 子類包裝：失敗時丟 `AxisTrackingError(node, reason)`，不印 traceback，並剝掉 Interpreter 的「While executing…」雜訊。
- 各 Kind 的長度一致性檢查：`POINTWISE/LAYOUT/RNN/SYNC` 長度不變；`WINDOW (L+pl+pr-k)//s+1`；`CONVT (L-1)s-2p+k+op`；`UPSAMPLE L·f`；`CROP L-c`。
- 動態長度整數（`x.size(t)`、`x.shape[t]`、其整數運算）只允許流入 view/reshape/expand/new_*；流入 tensor 運算（`arange`、`x * x.size(-1)`）→ 報錯。
- RNN 的 final state（`getitem 1`）只允許被 output 或 tuple-getitem 消費。

## registry 規則摘要（`registry/`）

- getitem：時間軸整數索引 / 有 step / `:c` 前綴 / `-c:` 後綴 / 同時有 start+stop / **[新增]** 動態邊界 → 報錯；`x[..., c:]` → CROP_HEAD、`x[..., :-c]` → CROP_TAIL，
  **[變更]** 其餘維度的索引存於 `extra["rest_index"]`，builder 在 narrow 後補一個 getitem（如 `y[:, :1, 1:]`）。
- elementwise：所有帶時間軸的輸入右對齊位置需一致；不帶時間軸的 tensor 在該位置必須 size 1；≥2 個時間輸入 → SYNC。
- reduction / softmax / cumsum…：`dim` 含時間軸或為 None → 報錯，否則 pointwise（不做右對齊檢查）；cat/stack 沿時間軸 → 報錯。
- Linear 在 time ≠ 最後一維為 pointwise；matmul 只允許 time 為 batch 維；LayerNorm 的 normalized dims 不可含時間；BatchNorm 必須 eval。
- Conv `padding='same'`：`pl = total//2, pr = total - pl`；`padding_mode != 'zeros'` 報錯；functional conv/pool/convT/pad/interpolate 以位置/關鍵字綁定。
- Pool：MaxPool `pad_value=-inf`；`ceil_mode`、`return_indices`、AvgPool `count_include_pad=False` 且有時間 padding → 報錯。
- RNN：`bidirectional` 報錯；h0 只能是 None 或 get_attr 常數；time 位置依 batch_first 檢查；輸出 tuple 樹 `[t, None]` / `[t, (None, None)]`。
- 未知 op 預設報錯；`register_pointwise(target)` / `register_handler(target, fn)` 可擴充，
  自訂的 WINDOW / CONVT / UPSAMPLE op 再用 `register_recipe(kind, type, recipe)` 補上 emit 端。

## 數學（`analysis.py`）

**Frame rate**：`S`：placeholder 1；WINDOW `S·s`；CONVT `S/s`；UPSAMPLE `S/f`；SYNC 要求所有輸入 `S` 相等（否則 `AlignmentError`，
實務上 S 不等的分支長度必不等，會先在 ShapeProp 被擋）。**最小 hop** `H = lcm_n numerator(S_n)`；任何 hop 都接受，非 H 倍數只警告。

**RF 偏移量**（輸出 frame j 的錨點 = 網路輸入位置 `j·S`）：WINDOW `a' = a - pl·S, b' = b + (k_eff-1-pl)·S`；
CONVT `a' = a + (p-k_eff+1)/s·S, b' = b + (p/s)·S`；UPSAMPLE `a' = a - (f-1)/f·S, b' = b`；CROP_HEAD `+cS`；RNN `a = -inf`；SYNC `a = min, b = max`。
**[備註]** 區間在整數 stride 路徑上是緊的；跨分數 rate（convT/upsample）只保證 superset（測試僅對整數路徑要求緊）。

**Frame 數模擬**：`N_n(T)`，T = 0..T_max（`T_max = max(4H, 2·ceil(rf)+2H, 64)` 取 H 倍數）：
WINDOW `N = max(0, (pl + N_in - k_fwd)//s + 1)`，state frames `= pl + N_in - s·N`；SYNC `N = min_i N_i`，
**[變更]** 所有分支的 surplus 都保存於 `sync_surplus`（報表用），只對 max>0 的分支建立 sync state；
CONVT `N1 = s·N_in, N2 = max(0, N1-p), N = max(0, N2-h)`，states：tail(τ)、drop(p, int8 dummy)、hold(≤h)；
UPSAMPLE `f·N_in`；CROP_HEAD `max(0, N_in-c)` + drop dummy；CROP_TAIL `max(0, N_in-c)` + hold；RNN `N_in` + h(/c) 固定 shape。
Steady state 必然存在：在 `T = mH` 時所有 `N_n` 為同斜率的仿射函數，state 大小為其差 → 常數（非 H 倍數時以 H 為週期）。

**分支對齊**（`sync_details()`）：每個 SYNC node 列出各分支 `[a, b]`、centre `(a+b)/2`、`delay_steady / delay_max`（該分支 frame），
`misaligned = centre 不一致`（distill 的對齊條件）、`centre_spread`。Centre 不一致只是語意上的提醒，串流仍以 delay line 精確對齊。

## Builder 配方（`builder.py`）

`_Builder(gm, analysis, final, root)`：placeholder（原輸入 → states）、依 topological order 走原圖維護 `env`（Node 或 tuple-of-Node），
每個新 node 標記 `meta["orig"]`（working buffer 對應回原 node 用）。Root 為 dict，forward/flush 共用同一批 module / 參數（不 deepcopy）。

- POINTWISE/LAYOUT/CONST：`node_copy`；view/reshape 時間項改寫成 `size()` node；in-place 寫入在分析前由 `inplace.py` 改接並 clone **[變更]**（原為 in-place method 去 `_`）；`inplace=True` module 以淺拷貝關閉。
- WINDOW：`buf = cat([state, x] + [full(pr)] if final)`；`n_out = max(0, (L - (k_eff if final else k_fwd))//s + 1)`；
  `pb = pad(buf, ≥k_eff)`；`y = narrow(compute(pb), 0, n_out)`；`state' = narrow(buf, n_out·s, L - n_out·s)`，
  **[變更]** flush 時消耗量 `min(n_out·s, L)`（k<s 時可能超出）。
- SYNC：**[變更]** 所有時間輸入都納入 `min`（有 state 的用 `cat(state, x)`，沒有的直接用 x）；各自 narrow 後以 `node_copy` 發出原 op。
- RNN：`x1 = pad_to_≥1(x)`；`(out, h1) = rnn(x1, h)`；`y = narrow(out, n)`；`h' = h + (h1 - h)·(n > 0)`；env 為 `(y, h')` tuple 供原 getitem 取用。
- CONVT：`full = convT_nobias(pad_to_≥1(x))` narrow 到 `(n-1)s+k_eff` 並乘 `(n>0)`；overlap-add 進 `pad(tail, n·s)`；forward 吐前 `n·s`、留 τ；
  flush 接 `op` 個零全部釋放；drop 前 p frames（dummy 長度狀態）；hold 扣留 h（flush 改扣 D）；bias 以 `AddBias` 在吐出時加。
- UPSAMPLE：`narrow(upsample(pad_to_≥1(x)), 0, n·f)`；CROP_HEAD/CROP_TAIL：drop / hold FIFO 後補 `rest_index`。
- Output：`(原輸出結構, *new_states)`；flush 簽名 `flush_gm(x_last, *states)`。

## API（`__init__.py`, `runner.py`, `report.py`）

`streamize(model | gm, example_input, time_dim=-1, hop=None, batch_dim=0) -> StreamizeResult`（非 GraphModule 會先 `symbolic_trace`；
建圖後立刻量測 working buffer）。`StreamRunner(result, batch_size, device, dtype)`：`feed / flush(last=None) / run(x, hop | chunk_sizes) / reset`。
`verify_equivalence(gm, result, x, hops | chunk_sizes) -> max_abs_err`。`Report.to_table()` 欄位：
`node kind k s pl pr S rate a b rf lookahead in/call out/call state_frames keeping_bytes live_bytes`，
尾端摘要（min hop、S_out、RF、lookahead、keeping steady/max、working 峰值 node）與 branch alignment 區塊；`to_dict()` 可 JSON 序列化。

## model_zoo（初版 84；此節描述初版分類，之後新增的模組見 `model_zoo/__init__.py` 末行 import）

`ZooEntry(name, build, example_input, time_dim, tags, expect_error, batch_dim)`；`build()` 固定 seed 並 `eval()`。
`test_model_zoo.py` 對每個非報錯模型以 `assert_streams_equal` 驗證（hops {1, H, 2H, H+1, L/3, L} + 兩組隨機切塊，含空 chunk 與不足量尾段），
對報錯模型驗證丟出指定例外。分類：conv(12) / pool(6) / residual(9) / layout(9) / rnn(10) / upsample(12) / speech(6：spectrogram CRNN、
Conv-TasNet 式分離器、WaveNet gated、enhancement encoder-decoder、time-first VAD、多 rate 融合) / unsupported(20)。

## 實作步驟（全部完成 ✅）

1. ✅ 鷹架、pyproject、errors/temporal、pytest。
2. ✅ registry 萃取器與表格。
3. ✅ axis（2L 推論、deferred error、batch 軸）。
4. ✅ analysis（S/a/b、H、模擬、sync、state 大小）；測試：閉式解 vs 模擬、autograd 經驗 RF == `[a, b]`。
5. ✅ builder WINDOW + pointwise、runner、兩張 graph；zoo conv/pool。
6. ✅ SYNC + CROP/PAD；zoo residual/layout。
7. ✅ RNN；zoo rnn。
8. ✅ CONVT + UPSAMPLE；zoo upsample（含全網格測試、2d、U-Net）。
9. ✅ report（keeping/working buffer、表格）。
10. ✅ zoo speech/unsupported、fuzz、README、examples/crnn.py。
11. ✅ **[新增]** 分支對齊報表（`sync_details`、`MISALIGNED` 標記）；動態時間 slice 明確報錯。
12. ✅ **[新增]** 真實 pre-trained 模型驗證：Demucs dns48 adapter（`model_zoo/pretrained_demucs.py`）、`length_step`、`nn.GLU`、
    `ZooEntry.hops / length_step`、`ZooUnavailable`；`examples/demucs_dns48.py` 以 5 s VOiCES 含噪語音實測：
    最小 hop 16 ms、lookahead 47.7 ms、stream vs offline 7e-8 / 109 dB、keeping 187 KiB、working 701 KiB；
    官方 `DemucsStreamer`（41 ms）對 offline 僅 7.7 dB（running normalization 近似）。

13. ✅ **[新增]** torch.export / PT2E 量化 graph（2026-09-28）：`streamization/export.py`（`normalize_exported` 移除 guard / assert /
    dead node、還原 pytree 輸出結構；`export_for_streaming` 以 `Dim.AUTO` export）；`registry/handlers/aten.py`（ATen OpOverload 重用
    Python API handler、`slice.Tensor` / `select.int` / `constant_pad_nd` / nearest-exact 等專屬形式）；`registry/handlers/quant.py`
    （static q/dq pointwise、dynamic per-tensor 拒絕、per-token 在時間非最後一維時 pointwise；min/max observer 可串流校正，
    moving-average / histogram / 觀測中的 FakeQuantize 拒絕）；ATen RNN（扁平 `(y, h, c)`）；`streamize()` 在 shape probe 後還原 buffer。
    順手修正 `F.batch_norm` 右對齊誤判、空 dim list、functional conv2d `'same'`。`tests/test_export.py`（74 個 zoo 模型 export 後
    float64 串流，1 xfail）、`tests/test_pt2e.py`（torchao，71 個量化模型對量化後 offline 等價）；`examples/pt2e_crnn.py`；詳見 `docs/pt2e.md`。

14. ✅ **[新增]** 整數 state（2026-09-28）：`analysis._assign_int_states` 把輸入直接來自 dequantize 的 FIFO / SYNC delay line /
    CROP_TAIL hold 改存整數幀（`quant.Decoder`：0 → zp、-inf → qmin、其他常數需能精確表示，否則維持 float），
    builder 在 concat / pad 之後才 decode（`_decode`），conv 的輸入重新直接是 dequantize。`streamize(int_state=True)` 預設開啟；
    71 個量化 zoo 模型開 / 關逐 bit 相同，`examples/pt2e_crnn.py` 的 keeping buffer 352 → 232 bytes。

15. ✅ **[新增]** steady-state graph（2026-09-28）：`streamization/steady.py`（`warm_up` 找暖機次數 W、`specialize` 把長度算術摺成常數、
    移除恆等 narrow / 全 0 pad / 空 state）、`StreamizeResult.export_steady(hop)`、`runner.SteadyRunner`（暖機與 flush 走 eager）。
    steady graph 與 forward_gm 逐 bit 相同；量化 conv 的 backend pattern 數與 offline 相同；以 ExecuTorch + XNNPACK lower
    （`executorch` extra）後，暖機之後一個 receptive field 起與 lower 後的 offline 模型逐 bit 相同。`examples/pt2e_xnnpack.py`。

16. ✅ **[新增]** sub-pixel transposed conv（2026-09-28）：`rewrite.subpixel_convtranspose` 把 convT 改寫成
    conv（s·Cout channel）+ 逐軸時間交錯 + 固定裁切；`shape.time_merge_factor` 讓「時間與內側維度合併」的
    reshape / flatten 成為 UPSAMPLE（`interleave` recipe）；`export_for_streaming(subpixel_convtranspose=True)`，並一律把
    max_pool1d 以等價的 max_pool2d export（torch.export 會把 max_pool1d 的長度寫死）。13 個 convT zoo 模型（含 dns48）
    串流等於原模型；量化後每個 conv 可融合；XNNPACK 上 6 個 convT 模型與 lower 後的 offline 模型逐 bit 相同。

17. ✅ **[新增]** convert_pt2e 之後的 sub-pixel 改寫（2026-09-28）：`subpixel_convtranspose` 認得 `dequantize(int8 get_attr)` 的 weight / bias，
    重排 int 值（未使用的 tap 填 zero point）、per-channel scale / zp 依相位重複，並把後面的 relu / quantize 移到交錯之前；
    activation qparams 不變。per-tensor 與 per-channel 在 XNNPACK 上都與原本 `dq → convT → q` 模型逐 bit 相同（offline 與串流）。
    `streamize` 預設對量化的 transposed conv 套用（`subpixel_convtranspose=None`；`False` 關閉、`True` 連 float 的也改寫）。

18. ✅ **[新增]** running / sliding statistics over time（`0b5068e`）：`Kind.SCAN`（第 11 個 Kind，沿時間 cumsum，以一個累加 frame 為 state，
    `StateSpec` role `acc`）；`streamization::linear_scan`（`decay * s_{j-1} + x_j`，`torch.library` custom op）；`Tensor.unfold` 沿時間成為 WINDOW
    （`unfold` recipe；`nn.Unfold` / `F.unfold` 仍拒絕）；時間折進 batch 維時接受 GroupNorm / InstanceNorm；`max/min/median(dim)`、`*_like` factory。
    模型端的 op 在 `streamization/ops/`（`CumulativeMean`、`CumulativeLayerNorm`、`ExponentialMovingAverage`、`SlidingWindowStat`）。
    zoo 新增結構忠實的 DBMIF backbone（原始被拒絕的 op 以負面 entry 保留）與各 op 的 entry；帶 `no_export` / `no_pt2e` tag 的 entry 跳過 export / PT2E 測試。

## 驗證方式

- `.venv/bin/python -m pytest`（建議加 `-p no:logging -p no:warnings` 精簡輸出）：目前全數通過（數量見 `pytest --collect-only`）。
- `.venv/bin/python examples/pt2e_crnn.py`：export → prepare_pt2e → 串流校正 → convert_pt2e → 串流 int8 模型（需 `pt2e` extra / torchao）。
- `.venv/bin/python examples/crnn.py`：印報表、逐 chunk 串流、跨 hop 誤差（~6e-8）。
- `.venv/bin/python examples/demucs_dns48.py`：真實模型 + 真實音訊（需 `uv pip install --no-deps denoiser soundfile`，首次執行下載 71 MB 權重與 160 KB 音檔）。

## 已知限制 / 後續（v2 候選）

- linear/bilinear interpolation、`ceil_mode` pooling、reflect/replicate/circular pad、`padding_mode != 'zeros'`、bidirectional RNN、attention → 報錯。
- 只支援單一帶時間軸的 tensor 輸入；`init_state` 的 batch 預設為範例 batch（RNN 常數 h0 時不可改 batch）。
- warm-up 期間 shape 會變；steady state 在 H 倍數 hop 下 shape 固定（可考慮 `torch.compile` 靜態版本）。
- 「bit-exact」實際為 allclose（不同 chunk 長度可能走不同 kernel）。
- 分數 rate 路徑的 RF 區間為 superset；若需精確依賴集合需改為逐 frame 追蹤。

## [新增] 後續計畫：驗證強化，再支援 attention（2026-11-20 規劃，尚未實作）

目標有兩個，順序固定：**(A)** 確認程式碼架構清晰、沒有錯誤，並建立可靠的驗證機制；**(B)** 驗證做完後，支援 attention block 與更多 op。
先做 A 的原因：attention 會讓 state 不再是定長（KV cache）、也牽涉 causal mask 與 lookahead 語意，
新 op 進來之前，要先有能自動探索「任意 chunking」的測試框架，新 op 才會自動被 fuzz 到。

要證明的契約：任意 chunking 之下，`concat(stream outputs) + flush` 等於 offline 輸出。

### 現有防線（盤點）

- 等價性 oracle：`assert_streams_equal`（float64、固定 hop 組合加少量隨機 chunking，並要求輸出不小到與全 0 無法區分）。
- Zoo 回歸：`test_model_zoo.py` / `test_export.py` / `test_pt2e.py` 自動掃描 `model_zoo`（數量見 `len(ZOO)`）。
- `test_fuzz.py`：固定 seed 的隨機 Sequential 鏈（只有一個 test function）。
- RF 外部參照：對照 Google receptive_field 表；autograd 實證只對 `resnet_v1_50`。
- steady graph（`test_steady.py`、`test_lowering.py`）與 registry golden fingerprint。
- **沒有 CI**（無 `.github/`），全套測試要跑數分鐘，容易被跳過。

### 缺口與優先順序

**P0：最便宜、CP 值最高（放在同一個 PR）**

1. ✅ 加最小 CI workflow：跑快速子集，慢的測試（pretrained、lowering）另外標記。（2026-11-20 完成）`.github/workflows/ci.yml`：
   PR 與 push 到 master 跑 `-m "not slow"`（本機約 1 分鐘）；手動與每週跑 `-m "not network"`。
   `slow` / `network` marker 登記在 `pyproject.toml`，名單依 `--durations` 實測（`tests/conftest.py` 的 `_SLOW_ZOO`）。
2. ✅ 以 Hypothesis 讓 chunk 序列成為生成輸入，取代每模型 1 到 2 組固定 seed 的隨機切法。（2026-11-20 完成）
   `tests/strategies.py` 的 `chunk_sizes(length, hop)`：大小集中在空、1、`hop` 加減 1、`2·hop`、整段，其餘均勻；任何位置（含最後一個 frame 之後）
   都可出現空 chunk。`tests/test_property_chunking.py` 對每個非報錯、非 pretrained、未指定 `hops` 的 zoo entry 各生成 12 組 chunking
   （重模型依 `_SLOW_ZOO` 標 `slow`）。
3. ✅ 擴大 fuzz。（2026-11-20 完成）`tests/test_property_fuzz.py`：模型、shape 與 chunking 全部由 Hypothesis 生成，失敗時 shrink 成最小模型。
   涵蓋 batch 1..3、channel 1..4、長度 30..150、三種 layout（`(B,C,T)`、`(B,T,C)` 時間在中間、`(B,C,T,F)` 的 2D conv / pool，time_dim=2）、
   一或兩個輸出（第二個從網路中段取出，rate 不同）、conv / pool / residual / causal / crop / activation / convT / upsample / GRU。
   **未涵蓋：多輸入**——`streamize` 本來就只支援單一帶時間軸的輸入（見「已知限制」）。
   深跑：`STREAMIZATION_EXAMPLES=1500 pytest tests/test_property_fuzz.py`（本機約 1 分鐘）。首次 1500 例沒有發現新問題；
   fast 子集耗時約 58 → 67 秒。
   **注意**：人為把 builder 的消耗 frame 數改錯時，新舊測試（`test_fuzz`、`test_model_zoo`）都會失敗，所以這個破壞量不出新測試的增量價值，
   那要等第 8 項 mutation testing。

**P1：驗證別的層次**

4. ✅ Differential oracle（2026-11-20 完成）：`tests/test_differential.py`：生成的模型上比對 offline、eager stream、`SteadyRunner`
   （steady 的輸入與 zoo 無關，這是 `test_steady.py` 沒涵蓋的）。**發現**：多 channel 的 2D conv 上 steady 與 `forward_gm` 並非逐 bit 相同，
   差約 2e-16（float64 的 1 ULP）：steady state 餵給 conv 的是 strided view，eager 圖裡是 contiguous 拷貝，backend 換了 kernel / 加總順序。
   1D 模型與整個 zoo 仍逐 bit 相同；測試對 2D 模型改用 1e-12 容差，CLAUDE.md 的 bit-exact 規則已註明這個例外。
5. ✅ Metamorphic 性質（2026-11-20 完成）：`tests/test_metamorphic.py`：(a) 同一個 runner 跑兩種 chunking、中間還丟棄一個沒 flush 的 stream，
   第二次仍等於 offline（抓 `reset` / `flush` 沒清乾淨的 state）；(b) 輸入前面補 `m·min_hop` 個零，RF 完全在訊號內的輸出 frame 在 `P/S` 個 frame
   之後原樣出現（只對整數 S、有限 `a` 的模型；含 head crop 或 ConvTranspose 的模型排除：crop 或轉置卷積的 `padding` 丟掉開頭 frame，之後再 pad 會在被清空的位置補零，破壞前提）。
   原計畫的「整段跑等於分段跑再串接」就是 chunking 本身，已被 P0 的 chunking property 涵蓋，不另做。
6. ✅ 分析層獨立驗證（2026-11-20 完成）：`tests/test_analysis_empirical.py`，不經過串流 runtime：
   (a) RF：對輸出 frame j 的隨機投影做 autograd，在許多組輸入（尺度 0.1 到 100 輪流）上取有梯度的輸入時間步聯集。實測集合必須落在宣稱的
   `[jS+a, jS+b]` 內（否則串流會缺資料）；zoo 模型在只有整數 rate 的 WINDOW 時，極值必須等於宣稱（含 convT / upsample 的只檢查 subset，見「分數 rate 路徑」）。
   生成的模型只檢查 subset：多層單 channel ReLU 串在一起時，最外側 tap 要每一層同時打開才有梯度，要求頂到邊在統計上不可靠。
   (b) state：暖機後實際持有的 state bytes 等於 `keeping_bytes`，且任何一次呼叫都不超過 `keeping_bytes_max`。
   **過程中的教訓**：先用「對單一輸入加大擾動」量 RF，在 `dense_concat` 與 `maxpool_dilated_negative_input` 上量不到最外側的 tap
   （ReLU 方向性、`-abs(x)` 只會降低值），改用多輸入的梯度才對。沒有找到分析本身的錯誤。
   不在範圍：`hops` / `length_step` 指定的重模型（resnet、dbmif 等）；lookahead 的經驗驗證（`lookahead == b` 已由 RF 測試固定）。
7. ✅ 錯誤路徑性質（2026-11-20 完成）：`tests/test_error_paths.py`：生成的 `(B,C,T)` 鏈中，在隨機位置混入一個刻意不友善的 op（共 27 種：`_HOSTILE` 的 25 種加 bidirectional GRU 與 `linear_over_time`；
   沿時間的 mean / std / sum / softmax / layer_norm / adaptive pool / flip / roll / sort / cummax、reflect / replicate / circular pad、
   動態切片與 `arange`、線性插值與非整數 upsample、`ceil_mode` pool、有 step 或前後都有界的時間切片、沿時間 cat、attention 與 causal attention，
   其中固定 `in_features` 的 Linear 作用在時間軸；`first_difference` 與 `cumsum` 是工具可能支援的，用來涵蓋「被接受」那一側）。
   `streamize` 只有兩種可接受的結果：丟出**指名節點**的 `StreamizationError`，或回傳一個在生成的 chunking 下與 offline 相等的 stream；
   其他型別的例外、或被接受卻串流錯誤，都算失敗。**結果**：1500 例與另外 3 個 seed 各 800 例，沒有找到違反；27 種 op 全部被抽到
   （`first_difference`、`cumsum` 被接受且正確，其餘一律 `UnsupportedOpError`，訊息都指名節點）。
   另有一個 meta 測試：在 `scoped()` 內把 `torch.flip` 註冊成 pointwise，斷言這個性質確實會失敗（`stream is wrong`），證明它抓得到「被錯誤放行」。
   **注意**：這證明的是「目前已知的不友善 op 都被正確處理」；清單之外的 op 要靠新增到 `_HOSTILE`。attention 的支援（P2 第 10 項）上線時，
   `attention` / `causal_attention`（手刻的 matmul，T×T 張量）、`sdpa_full`、`sdpa_causal`（state 無上界）**上線後都仍然**被拒絕；
   attention 實作時要在 `_HOSTILE` 新增一個視窗 attention 的項目，那一項才是「被拒絕 → 必須串流得精確」。

**P2：加 attention 之前要完成**

8. ✅ Mutation testing（2026-11-20 完成，mutmut 3.8.1）：`[tool.mutmut]` 設定在 `pyproject.toml`，只對 `analysis.py` 與 `builder.py` 變異，
   測試是 `-m "not slow"` 的快速子集。**結果**：2787 個 mutant，第一次跑 2774 個被殺（99.5%）、1 個逾時（無窮迴圈，等同被偵測）、12 個存活。
   12 個存活者逐一判斷：
   - **7 個是測試缺口，已補測試後殺掉**：`sync_details` 的 `centre_spread`（原測試的 centre 剛好有 0，`max-min` 與 `max+min` 分不出來）、
     沒有 centre 的 RNN 分支、全是 RNN 分支；`getattr_recursive`（h0 放在巢狀子模組、get_attr 目標是 `sub.h0`，原本零覆蓋）；
     `emit_framewise_rnn` 的 `batch_first=False`（唯一的覆蓋是 `slow`/`network` 的 GTCRN，快速子集看不到）。補了 8 個測試。
   - **5 個等價，不處理**：`emit_scan` 多補一個之後會被 narrow 掉的 frame（2 個）、多傳 `dtype=None`（1 個）；`sync_details` 兩個 guard
     （`spec is None`、`sync_surplus` 為空）在 90 個 zoo 模型的 693 個 SYNC 節點上一次都沒觸發，是防禦性程式碼。前三個我用 `mutmut apply`
     把 mutant 套到原始碼、跑它們的 72 個測試確認（mutmut 自己跑這三個時 worker 會 segfault，是 fork 後 torch / OpenMP 的問題，與 mutant 無關）。
   **延伸到 `registry/handlers/`（2026-11-20）**：mutmut 的 fork 模式不會變異 import 時就執行的 closure（工廠函式、`install()`），
   那些 mutant 會假性存活，forkserver 又會因 torch / executorch 而 abort，所以改用自製 harness：每個 mutant 用 `mutmut apply` 套到
   私有 repo 副本、各跑一次全新的 pytest（可續跑、七個 worker）。1040 個判斷邏輯 mutant：661 被殺、379 存活；724 個 `install` mutant：
   345 個因 import 崩潰視為被殺、331 被殺、48 存活。**最重要的發現**：`matmul`、`softmax`、`GLU` 在 zoo 與 tests 裡只有被拒絕的反例，
   沒有任何「接受並串流得精確」的測試（matmul 是 attention 的前置）。補了 `tests/test_call_forms.py`（算子在各種寫法下串流：模組 /
   `F.` / `torch.` / 方法、位置 / 關鍵字參數、負 dim；slice 的 fx 與 export 兩條路徑；pool、conv padding 的各種寫法與函式形式 conv）、
   `tests/test_quant_handlers.py`（torchao affine、per-token、dynamic per-tensor、observer、FakeQuantize）與 `tests/test_rnn.py`
   的各 RNN 種類（LSTM / GRU / RNN tanh / relu）折進 batch 與常數 h0。剩下的存活者大多是等價（`F.conv1d is torch.conv1d`，註冊了兩次）、
   錯誤訊息被換成 `None`，或被長度探針擋在前面的防禦分支（沿時間軸收縮的 matmul、沿時間軸的 LayerNorm / per-channel observer，
   整合測試碰不到）。**測試過程發現的限制**：(1) fx 路徑下折進 batch 的 `nn.LSTM`，若使用它的 `h` / `c`，巢狀 tuple 的 `getitem`
   會丟掉 `folded` 標記，被點名拒絕（不會算錯；ATen 形式正常）；(2) torchao 的 `quantize_affine` 本身對 flush 餵的零長度 chunk 會崩潰；
   (3) torchao 的算子只有在 registry 首次安裝前 torchao 已被 import 才會註冊，因此 `test_quant_handlers.py` 用 `scoped()` 重新安裝 quant 家族。
   **這個分數的意義與限制**：它說明 P0、P1 加上原有測試，對這兩個檔案的運算子 / 常數 / 比較 / 布林變異幾乎都能偵測。沒涵蓋：
   `axis.py`、`steady.py`、`runner.py`、`rewrite.py`、`export.py`、`rnn_ops.py` 與整個 `registry/`（handlers 的判斷邏輯最多，下一步最值得跑）；
   只被 `slow` 測試覆蓋的 mutant 在快速子集下會顯示成存活（這次的 `emit_framewise_rnn` 就是）；mutmut 只做語法層的變異，
   不會產生「演算法換一種寫法」的錯誤。
9. ✅ Coverage（2026-11-20 完成，`pytest-cov`，`-m "not slow"`，含分支覆蓋）：整體 92%（3963 行、1362 個分支），`recipes/` 與核心 95% 以上，
   最低的是 `registry/handlers/` 的 83–88%。未執行的行幾乎分成兩類：(a) 每個 handler 開頭的 `return const_spec(ctx)`——算子作用在沒有時間軸的
   常數上，從沒被測過；attention 的 mask、位置編碼正是這樣算出來的（softmax / matmul / cat 作用在常數上），所以是第 10 項的前置。補了
   `tests/test_constant_branches.py`（25 個算子對常數的案例）；(b) 可到達的 `raise ctx.err(...)` 拒絕分支，補了
   `tests/test_rejections_by_name.py`（return_indices、負的 / 動態的時間 pad、`size=` 的 interpolate、非常數 h0、時間軸擺錯的 RNN、
   tensor 索引、動態 `dim`）。補完後整體 93%，handlers 提高到 85–94%。**剩下的不補**：沿時間軸收縮的 matmul / LayerNorm / softmax
   （被長度探針先擋下，整合測試碰不到）、`F.conv` 的權重不是節點、torchao 與只在 export 圖才有的常數分支、`getattr` 的防禦性
   `return None`。結論與第 8 項一致：**沒有發現沒被執行的真正串流邏輯**，缺的是「常數」與「被拒絕」兩種路徑。
   執行方式：`uv pip install pytest-cov`，`.venv/bin/python -m pytest -p no:logging -p no:warnings -m "not slow" --cov=streamization --cov-branch --cov-report=term-missing:skip-covered`（約 3 分鐘）。
10. ✅ Attention 前置（2026-11-20 完成；只做驗證與設計，**尚未實作 attention**）：
   **(a) 框架對新 op 的涵蓋**：`test_error_paths`（`_HOSTILE`）新增 `sdpa_full`、`sdpa_causal`，現在與上線後都被點名拒絕（回歸保護，防止被誤放行）；`test_model_zoo` / `test_export` / `test_pt2e` / `test_differential` / `test_metamorphic` 會自動撿起新的 zoo 項目；
   **不會自動涵蓋**的只有生成模型（`test_property_fuzz.layer_specs`）：要手動加一個 `attn` layer spec。
   **(b) 參考實作**：`tests/test_attention_prototype.py` 用純 torch 寫了「逐 chunk 的帶狀注意力」（不經過函式庫），Hypothesis 證明它在任意切法下
   等於離線的帶遮罩注意力：過去 `past` 幀（或無限）、未來 `future` 幀、KV cache 有界、flush 用現有的 key 回答剩下的 query。另一個測試證明
   **KV cache 不能像 FIFO 那樣用零初始化**（零 key 的分數是 0，會搶走 softmax 權重），必須「從空開始、長到視窗大小」。
   **(c) 設計（待實作）**：
   - **範圍（決定：只接受視窗 attention）**：只支援有界視窗的 self-attention，q / k / v 來自同一條串流且對齊（像 `cat` 的 `check_align`）。
     以下**一律拒絕**：手刻的 T×T matmul、cross-attention（k / v 來自另一條串流）、全域（非因果）attention，以及
     **純因果 `is_causal=True`（`past=None`，KV cache 沒有上界）**。`F.scaled_dot_product_attention` / `nn.MultiheadAttention` 只在
     能確認 mask 是有界視窗時才接受，v1 先走下面的 `ops/` 模組。
   - **Kind 與 spec**：新增 `Kind.ATTN`：`S=1`，感受野 `a = -past`（有限）、`b = future`（因果視窗為 0）。輸出延遲 `future` 幀，
     與 WINDOW 的 `pr` 同一套 lag 機制；`StateSpec.role = "kv"`。
   - **State**：K、V 兩個 cache，**從空開始**、修剪到 `past` 幀；因此不會有 FIFO 的 `init_frames` 零補。有 lookahead 時還要保留尚未能回答的 `future` 個 query。
     這是現有的「起始為空的 state」（steady 圖的 warm-up 機制已支援）。
   - **Mask**：不接受任意 tensor mask，也不接受 `is_causal=True`；視窗用一個明確的 `ops/` 模組（如 `WindowAttention(past, future)`，`past` 必須是有限整數）。
     原因：`triu(ones(T, T))` 的長度是動態的，會被「動態長度只能餵 view / reshape / expand」擋下，而且任意 mask 無法保證有限感受野。
   - **有限性（已決定）**：拒絕 state 沒有上界的 KV cache（`past=None`）。不提供 `max_context` 之類會讓結果偏離離線的退路；使用者要純因果就自己改成視窗 attention。
     參考實作的 `past=None` 只用來證明代數，不會成為支援的功能。
   - **不處理**：絕對位置編碼與 RoPE（需要「已處理幀數」計數器 state）、區塊式 mask（不是平移不變，只在 hop 為區塊倍數時成立，要走 `length_step`）。
   - **實作清單**：handler 與 recipe、builder 的 cache concat 與帶狀 mask（由 state 長度算 offset）、`attn` layer spec、zoo（因果 SDPA、視窗 MHA、一個被拒的全域）、
     steady 圖、course 與 README 同步、mutation 針對新 handler 再跑一次。
   - **已知風險**：softmax 的正規化只在視窗內，沒有全域統計，所以精確；但加總順序不同，容差用 float64 的 `1e-9`。

**視窗 attention 實作（2026-11-20）**：實作結果與第 10 項的設計不同，而且更簡單：**不需要新的 `Kind.ATTN`，也不改 builder、analysis、registry**。
視窗 attention 在數學上就是「零補 → `unfold` 取視窗 → 在視窗維上做 softmax」，而 `F.pad` 與 `Tensor.unfold` 都已經是 `Kind.WINDOW`，
softmax 作用在視窗維所以對時間是逐幀的；補出來的格子用一個跟 key 一樣開視窗的 `valid` channel 遮掉（零 key 會搶權重，第 10 項已證明）。
所以 `streamization.ops.WindowAttention` / `window_attention` 只是一個 `ops/` 模組（`ops/attention.py`，約 80 行），串流行為全由既有機制提供：
state 是最近 `past + future` 幀的 key / value（由 WINDOW 的 FIFO 提供，不會長大）、輸出延遲 `future` 幀（SYNC 補齊殘差）、flush 用現有的 key 回答剩下的 query。
驗證：zoo 新增 6 項（`model_zoo/attention.py`：因果、lookahead、堆疊、conv 之後、函式形式，外加被拒絕的 `bad_causal_sdpa`），自動被 chunking property、
differential、metamorphic、export、steady 撿起；`tests/test_window_attention.py`（對照帶遮罩的離線 attention、各種窗口形狀、Hypothesis 任意切法、state 有界、
export 路徑、padding 不被注意）；生成模型加了 `attn` layer spec；`_HOSTILE` 新增 `window_attention`（被接受且必須精確）。長搜尋（`STREAMIZATION_EXAMPLES=600`）無失敗。
**仍然拒絕**：`past=None`（建構時就 `ValueError`）、融合的 `scaled_dot_product_attention` / `nn.MultiheadAttention`、手刻的 T×T attention、cross-attention、block-wise mask、絕對 / 旋轉位置。
**視窗 attention 的 mutation testing**：`ops/attention.py` 共 175 個 mutant。mutmut 自己的 fork 模式回報全部被殺，但用自製 harness 重驗
（每個 mutant 一個全新 pytest）有 20 個存活，兩者不一致。**原因**：預設參數被改掉（`future=0` → `1`、`bias=True` → `None`）時，mutmut 在 fork 模式下
回報被殺，但實際的測試並不會失敗——「串流等於離線」比的是**同一個**被改過的模組，預設值、bias、window 參數傳錯位置對兩邊的影響一樣。
補了「模組輸出等於獨立手寫的參考實作」、預設值為因果、各 projection 的 bias、任意 rank 的前導維度（`unfold(-2)` 對 4D 與 `unfold(2)` 等價，要用其他 rank
才分得出來）、錯誤訊息的內容。補完後 174 個被殺，剩下 1 個等價（`float("-inf")` 與 `float("-INF")` 相同）。
**教訓**：對只比較「串流 vs 離線」的測試，預設參數與傳參位置類的 mutant 要靠獨立的參考實作才抓得到；fork 模式的「被殺」對這類 mutant 不可信。
**mutmut 的「被殺」不可信（2026-11-21 發現）**：從 `analysis.py`、`builder.py` 與各 handler 中 mutmut 報告「被殺」的 mutant 隨機抽 156 個，
用 harness 重驗（每個 mutant 一個全新 pytest），**30 個（19%）其實存活**。其中 `analyze(..., int_state=True)` 改成 `False`（呼叫端永遠明確傳入）與
`spec.extra.get("output")` 改成 `get(None)` 是不可能被殺的等價 mutant，卻被 mutmut 報成被殺，所以先前「2774 / 2787 被殺（99.5%）」與
handlers 的被殺數都是**高估**，真實的被殺率大約是 81%（n=156，誤差範圍約 13–26 個百分點的存活率）。mutmut 為何誤判，沒有查出來；
fork 模式下被殺的判定不能當作證據，要用 harness 重驗。對這 30 個：**補了 5 個真缺口**（`tests/test_core_gaps.py`：池化預設 stride = kernel、
`ConstantPad1d` 的 `value`、一個元素的 padding list 套到每個空間維、`x.dtype` 等屬性、batch 與其他維合併時 state shape 記成 `B*k`），**25 個仍存活**：
約 9 個是等價（預設值或不影響行為的 key / 名稱）、約 7 個只是錯誤訊息，另有 9 個看起來可能是真缺口但沒有補
（`emit_copy` 的 reshape 參數形式、`_getitem` 的 `dyn_time`、`_fold_spec` 的條件、`emit_sync` 的 int8 state 解碼、`_time_src`、`window_spec` 的 `extra["k"]`、
`emit_convt` 無 lookahead 時的 hold、`shape._size` 的 `dim` 關鍵字、`_getitem` 的 `shape_of`）。**後續全面重驗（2026-11-21，已做）**：`analysis.py`、`builder.py` 與 handlers 共 4964 個 mutant 全部用 harness 重驗（每個 mutant 一個全新 pytest，`--hypothesis-seed=0`，
逾時 200 秒算被殺）。第一輪 3924 被殺、1040 存活；harness 的 `selected` 模式只跑覆蓋率快照指到的測試，而那份快照早於後來新增的測試檔，所以存活判定偏悲觀，
後面改用 `full` 模式（跑整個快速子集）重跑，結果以 `full` 為準。**補測試後的數字（PR #16 到 #20）**：約 4510 個被殺（約 91%）、約 450 個存活。
新增測試檔：`test_getitem_gaps.py`、`test_copy_gaps.py`、`test_state_specs.py`（PR #16）、`test_shape_gaps.py`、`test_analysis_gaps.py`（PR #17）、
`test_mutation_gaps_5.py`（PR #18）、`test_quant_sync_gaps.py`、`test_kwarg_forms.py`、`test_observer_inplace_gaps.py`（PR #20）；其中找到一個真缺口（LSTM 最終狀態以 `(h, c)` 被消耗時被默默接受，現在會拒絕）。
**存活者的性質**：328 個在 builder / helpers / recurrent / resample / window / quant / aten / pointwise（分類：logic 131、literal 100、message 97；PR #18 與 #20 共殺約 60 個），
另有約 120 個在 shape / analysis。查證後有一批是等價或走不到：`emit_convt` 的 hold 分支（`hold` 存在時 `keep>0` 必成立）、`emit_copy` 的 `bsz<=0 / <=1`
（明確整數 batch 會讓 batch 軸追蹤停用，走不到 unfold 分支）、`_pad_module` 的 mode / value（Reflection / Replication pad 整個被禁用）、
`interpolate_fn` 的 `antialias` / `align_corners`（recipe 直接 `copy_node`）、`const_spec(None)`（`ctx` 被忽略）、長度探測會先擋下的錯誤訊息
（「has no time axis but varies along it」、Linear / LayerNorm 作用在時間軸）。**PR #20 查證**：`emit_sync` / `decoder_of` 的 int8 路徑已補（含 `forward_gm` 寫回 state 的 dtype）；關鍵字 / 省略參數的呼叫形式大多走不到，因為 `torch.fx.symbolic_trace` 會把 `F.interpolate` 之類包裝函式的參數全部補成明確值，預設值與參數名從不被讀，實務上等價；per-channel observer 沿時間軸的拒絕也走不到（observer 狀態形狀由 T 決定，長度探測先失敗）。
**仍未處理**：錯誤路徑的參數個數（少傳 `n.name`）、`max_(0, ...)` → `max_(1, ...)` 那組、`Builder.max_ / min_ / add` 的純 int 分支（可能是 dead code）。
**[變更] 已修（2026-11-22）**：以具名變數呼叫 in-place 方法再重複使用該變數，串流輸出會默默出錯（`emit_copy` 把 `x.add_()` 改成 out-of-place）。`streamization/inplace.py` 現在以一次 probe 偵測寫入與別名：能改接的精確串流，其他指名 node 拒絕。
**[變更] 已修（2026-11-22）**：`_buffers_preserved` 以副本換掉 buffer 物件，`streamize` 之後更新 buffer 時串流會默默沿用舊值。現在就地還原；只算一次的值（sub-pixel 權重、帶狀 mask、trace 時凍結的常數）改動時丟 `StaleResultError`。
**這些數字仍是近似值**：分類與「被殺」的區分用的是 harness 的單次結果，沒有逐個人工複查；mutmut 本身的「被殺」判定不可信。
**限制**：視窗展開（`unfold`）會讓每個 chunk 暫時多出 `window` 倍的 key / value 記憶體；`WindowAttention` 目前只有 batch-first 的 `(B, T, E)` 版本。

**暫不做**

- TLA+：目前沒有並發或協定要驗證，FIFO 與對齊是確定性資料流，property-based 加 oracle 已涵蓋。
  若之後做多執行緒或 on-device ring buffer 排程再評估。
- 全面型別 / 形式驗證：成本高，現階段不划算。

### 注意

以上優先順序是閱讀測試入口、`conftest.py`、`test_fuzz.py` 與 `runner.verify_equivalence` 後的判斷；
尚未實際跑過 coverage 與 mutation，「哪些分支沒被測到」是推測，第 8、9 項做完才有數據。
建議執行順序：1 到 3 → 4 到 6 → 7 → 8、9 → 10（attention）。
