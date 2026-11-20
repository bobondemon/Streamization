# 附錄 B — 名詞表

[← 回大綱](table_of_content_zh.md) · English: [appendix_b_glossary.md](appendix_b_glossary.md) · 下一頁：[回大綱](table_of_content_zh.md)

全書名詞依英文字母順序排列（符號依其字母歸類：`a`/`b` 在 A、`S` 在 S、`tau` 在 T）。每個詞條保留英文原名並附中文說明；定義使用各章與[附錄 A](appendix_a_formula_cheatsheet_zh.md) 的記號，最後一欄連到解釋該名詞的章節。程式碼位置為 `streamization/` 下的 `檔名:行號`，除非另有目錄。

## B.1 讀報表：欄位索引

`print(result.analysis)`（`Report.to_table()`，`streamization/report.py:185-209`；每列由 `rows()` 產生，`:149-168`）的每一欄對應到下面的哪個名詞：

| 欄位 | 內容 | 名詞 |
|---|---|---|
| `node` | 原始 `fx` node 的名稱（沒有 `S` 的 node 不列） | placeholder、`NodeInfo` |
| `kind` | `Kind.value` | `Kind` |
| `k` | `WINDOW` / `CONVT` 的 `k_eff`，其他為 `-` | dilation / `k_eff` |
| `s` | `WINDOW` / `CONVT` 的 stride `s` | `S` |
| `pl` | `WINDOW` 的左填補 `pl`，或 `CONVT` 的 padding `p` | left / right padding |
| `pr` | `WINDOW` 的右填補 `pr`（只有 `flush` 會用到） | left / right padding、flush |
| `S`、`rate` | 累積步幅與 `1/S` | `S`、rate |
| `a`、`b` | receptive-field 偏移量（`a = -inf` 代表 RNN） | `a`、`b` |
| `rf` | `b − a + 1` | receptive field |
| `lookahead` | `max(b, 0)` | lookahead |
| `in/call`、`out/call` | `hop / S_in`、`hop / S` | hop、min hop |
| `state_frames` | 該 node 時間 state 的 `steady_frames` 總和；只有固定 shape 的 state 時顯示 `fixed` | `StateSpec`、tail state、`h` / `c` states |
| `keeping_bytes` | 該 node 所有 state 的 `bytes_steady` 總和 | keeping buffer |
| `live_bytes` | 執行到這個 node 時同時存活的 storage 峰值 bytes（來自 `measure_working_buffer`） | working buffer |
| 摘要列 | `min hop`、`hop`、`S_out`、`receptive field`、`lookahead`；`keeping buffer`（steady / max）；`working buffer`（峰值 node） | min hop、`T_max`、keeping / working buffer |
| `branch alignment` 區塊 | 每個 `SYNC` node：各分支的 `[a, b]`、centre、delay（steady 與 max）；`aligned` 或 `MISALIGNED centres (spread …)` | `SYNC` node、centre / `MISALIGNED`、delay line |

## B.2 名詞 A–Z

### A

| 名詞 | 定義 | 參見 |
|---|---|---|
| `a`、`b`（receptive-field offsets，感受野偏移量） | 每個 node 的兩個 `Fraction`，使輸出幀 `j` 讀取網路輸入幀 `[j·S + a, j·S + b]`。純 conv 疊層時 `a ≤ 0 ≤ b`；RNN 之後 `a = −inf`。`−a` 是 Distill 的 effective padding，`b` 是 lookahead。`temporal.py:130-131`。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch10 §1.1](ch10_analysis_rf_pass_zh.md) |
| adapter（轉接模組） | 一層薄薄的 `nn.Module`：保留 pre-trained 模型可串流的核心不動，把 utterance-level 的黏合碼（整段訊號的 normalisation、`valid_length` 的 padding / 裁切、strided 重取樣、動態 slice）移到外面或改寫成 convolution。`model_zoo/pretrained_demucs.py`。 | [ch16 §1.1](ch16_case_study_demucs_dns48_zh.md) |
| `AlignmentError` | `_pass_rf` 發現 `SYNC` node 的帶時間軸輸入有不同的 `S`（Distill 式 11 不成立）時拋出。實務上幾乎碰不到：`S` 不同就代表長度不同，offline 模型早在 `ShapeProp` 就失敗了。`errors.py:27-33`、`analysis.py:123-126`。 | [ch04 §1.2](ch04_multipath_alignment_zh.md)、[ch07 §2.6](ch07_pipeline_and_data_structures_zh.md) |
| allclose tolerance（容差） | 「exact」的定義：`torch.cat(outs + [flush])` 與 offline 輸出在 fp32 下 `torch.allclose(rtol=1e-5, atol=1e-6)`，對任何切塊方式都成立；長度必須完全相等。`runner.py:148-177`、`README.md:319`。 | [ch14 §1.3](ch14_runner_and_report_zh.md) |
| anchor（錨點）`j·S` | node 的輸出幀 `j` 所對應的網路輸入位置；receptive field `[j·S + a, j·S + b]` 就是相對於它表示的。相鄰錨點相距 `S`（Distill 式 10）。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| `AxisTrackingError` | 階段 1 無法追蹤時間軸穿過某個 node 時拋出：模型在第二個長度或 batch `B+1` 下跑不動、變動的維度不唯一、或各 `Kind` 的長度檢查（`_expected_out_len`）失敗。`errors.py:18-24`、`axis.py`。 | [ch08 §1.3](ch08_axis_tracking_zh.md)、[ch07 §2.6](ch07_pipeline_and_data_structures_zh.md) |

### B

| 名詞 | 定義 | 參見 |
|---|---|---|
| batch axis（批次軸，`batch_dim`） | `ShapeProp` 在 batch `B+1` 下跑時會改變的那個維度；逐 node 記錄，並在符號 state shape 裡寫成 `'B'`，讓一次分析適用任何 batch 大小。可選：`batch_dim=None` 可關閉。`axis.py:161-203`。 | [ch08 §1.1](ch08_axis_tracking_zh.md)、[ch07 §1.3](ch07_pipeline_and_data_structures_zh.md) |

### C

| 名詞 | 定義 | 參見 |
|---|---|---|
| centre（中心）/ `MISALIGNED` | 一條分支的 receptive field 中心：`(a + b)/2`（Distill 式 10 取 `j = 0`）。若 `SYNC` node 各分支的中心不同（式 12 不成立），報表會把該 node 標成 `MISALIGNED` 並印出 `centre_spread`；串流仍然 exact，因為 delay line 會在時間上把分支重新對齊。`analysis.py:55-71` `sync_details`。 | [ch04 §1.2](ch04_multipath_alignment_zh.md) |
| chunk（區塊） | 一次 `runner.feed()` 餵入的序列片段；任何長度都可以，包括 0。結果與切塊方式無關（chunking independence）。 | [ch01 §1.1](ch01_overview_zh.md)、[ch06 §1.5](ch06_exact_fifo_semantics_zh.md) |
| context（上下文） | 一層除了目前 chunk 之外還需要的過去輸入幀（錨點之前的 `−a` 幀）；「把 offline 模型逐 chunk 跑」的天真做法在每個 chunk 邊界都會丟掉它們，FIFO 則把它們留住。 | [ch01 §1.2](ch01_overview_zh.md) |

### D

| 名詞 | 定義 | 參見 |
|---|---|---|
| delay line（延遲線）/ sync surplus | `SYNC` node 上逐分支的 FIFO，存放較快的分支已吐出、但最慢的分支還沒吐出的幀：`surplus_i(T) = N_i(T) − min_j N_j(T)`，以分支 `i` 自己的幀為單位。只有 surplus 曾經為正時才會建立 `sync` state。`analysis.py:207-216`、`builder.py:254-278` `emit_sync`。 | [ch04 §1.3](ch04_multipath_alignment_zh.md)、[ch12 §1.8](ch12_builder_window_and_sync_zh.md) |
| dilation（擴張）/ `k_eff` | 大小 `k`、dilation `d` 的 kernel 等同於大小 `k_eff = d·(k − 1) + 1` 的稠密 kernel；所有公式都用 `k_eff`。`temporal.py:34`、`registry/handlers/window.py:15-16`。 | [ch03 §1.2](ch03_receptive_field_single_path_zh.md) |
| drop state | 一個 shape `('T',)` 的 `int8` 張量，用它的 *長度* 記錄串流開頭還要丟掉幾幀：transposed conv 為 `max(0, p − s·N_in)`，`CROP_HEAD` 為 `max(0, c − N_in)`；steady state 時 0 bytes。`analysis.py:234-236, 242-245`。 | [ch11 §1.4](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.3](ch13_builder_rnn_convt_upsample_crop_zh.md) |

### E

| 名詞 | 定義 | 參見 |
|---|---|---|
| effective padding（有效填補） | Distill 的 `P_0`：receptive field 從錨點往前多遠開始。本 repo 中是輸出的 `−a`（`Report.effective_padding`；RNN 之後為 `None`）。`report.py:128-134`。 | [ch03 §1.4](ch03_receptive_field_single_path_zh.md)、[ch17 §1.2](ch17_case_study_rf_backbones_zh.md) |
| effective stride（有效步幅） | Distill 的 `S_0 = Π s_i`；與本 repo 的 `S` 完全相同（`Report.effective_stride`）。`report.py:123-126`。 | [ch03 §1.4](ch03_receptive_field_single_path_zh.md)、[ch17 §1.2](ch17_case_study_rf_backbones_zh.md) |

### F

| 名詞 | 定義 | 參見 |
|---|---|---|
| FIFO | 串流的契約：每個時間 node 都保有一個輸入緩衝，初始內容是它的 left padding；每次呼叫把 chunk 接上去、吐出所有已完全確定的輸出幀、留下其餘部分。不重算、不猜測。`README.md` "Semantics"。 | [ch06 §1.1](ch06_exact_fifo_semantics_zh.md) |
| flush | 串流結尾的呼叫（`runner.flush()` → `flush_gm`）：每個 window op 補上自己的 `pr` 幀 right padding，並改用 `k_eff` 而非 `k_fwd` 計數；transposed conv 釋放 tail，crop 釋放 `hold`。與「把網路輸入補零」不同。`wrappers.py:26-37`。 | [ch06 §1.4](ch06_exact_fifo_semantics_zh.md)、[ch12 §1.6](ch12_builder_window_and_sync_zh.md) |
| frame（幀） | 張量時間軸上的一個索引。「net-input frames（網路輸入幀）」是網路輸入的幀；某個 node 自己的相鄰幀相距 `S` 個網路輸入幀。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |

### H

| 名詞 | 定義 | 參見 |
|---|---|---|
| `h` / `c` states | `RNN` node 的 hidden state（LSTM 再加 cell state）：固定 shape、`time_dim=None`，初始為零或常數 `h0`（`init_tensor`）；只在 chunk 非空時更新（空 chunk 的 gate）。`analysis.py:250-268`、`builder.py:327-369` `emit_rnn`。 | [ch11 §1.3](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.2](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| hold state | 已經算出、但仍可能被 offline 的右側裁切移除的幀，forward 路徑先扣住：transposed conv 為 `min(N2, h)` 幀，`CROP_TAIL` 為 `min(N_in, c)`。由 `flush` 釋放。`analysis.py:237-239, 246-249`。 | [ch11 §1.4](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.5](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| hop | 每次 `feed()` 呼叫的網路輸入幀數。`result.hop` 是使用者給的值或最小 hop；在 `min_hop` 的倍數處，warm-up 後每次呼叫的 shape 都固定，否則為週期性（並警告）。`analysis.py:402-404`。 | [ch05 §1.6](ch05_fractional_rates_and_min_hop_zh.md)、[ch06 §1.6](ch06_exact_fifo_semantics_zh.md) |

### K

| 名詞 | 定義 | 參見 |
|---|---|---|
| `k_fwd` | `max(k_eff, s)`：forward 呼叫中用來 *計算* 吐出幀數的 kernel，避免 kernel 比 stride 短時消耗掉還沒到達的幀。`flush` 改用 `k_eff` 計數。`temporal.py:49-52`。 | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md)、[ch11 §1.3](ch11_analysis_counts_and_states_zh.md) |
| keeping buffer（跨呼叫保存的緩衝） | 在呼叫 *之間* 攜帶的 bytes：所有 `StateSpec` 大小的總和（conv FIFO、delay line、transposed-conv 的 tail / hold、drop 計數器、RNN state），在 steady state 與 warm-up 最大值兩處回報。這是嵌入式部署必須持久保存的部分。`analysis.py:73-79`。 | [ch06 §1.7](ch06_exact_fifo_semantics_zh.md)、[ch14 §3.2](ch14_runner_and_report_zh.md) |
| `Kind` | 為每個 node 分類的 enum：`POINTWISE`、`LAYOUT`、`WINDOW`、`SYNC`、`RNN`、`SCAN`、`CONVT`、`UPSAMPLE`、`CROP_HEAD`、`CROP_TAIL`、`CONST`。它決定 receptive-field 規則（ch10）、幀數規則（ch11）與 builder 的做法（ch12–13）。`temporal.py:14-24`。 | [ch07 §1.2](ch07_pipeline_and_data_structures_zh.md) |

### L

| 名詞 | 定義 | 參見 |
|---|---|---|
| left / right padding（左 / 右填補，`pl`、`pr`） | `WINDOW` op 在時間軸上的 padding。`pl` 成為 FIFO 的初始內容並把 `a` 移動 `−pl·S`；`pr` 只會由 `flush` 注入。`padding="same"` 依 PyTorch 的方式拆分。`temporal.py:36-37`、`registry/handlers/window.py:36-43`（`_conv_module`）。 | [ch06 §1.1](ch06_exact_fifo_semantics_zh.md)、[ch09 §2.5](ch09_registry_op_handlers_zh.md) |
| `length_step` | 軸追蹤用的第二個序列長度是 `L + length_step`（預設 `2L`）。只在 `L0 + k·P` 才合法的模型必須傳 `length_step=P`；否則 `axis.py:135-147` 會搜尋 smooth number 並警告。 | [ch08 §1.2](ch08_axis_tracking_zh.md)、[ch16 §1.3](ch16_case_study_demucs_dns48_zh.md) |
| lookahead（前瞻） | `max(b, 0)`：一個輸出幀需要錨點 *之後* 多少個網路輸入幀。串流的前 `b` 個輸入幀什麼都不吐；exact streamer 的延遲是 `lookahead + hop`。`temporal.py:157-159`。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch06 §1.3](ch06_exact_fifo_semantics_zh.md)、[ch16 §1.4](ch16_case_study_demucs_dns48_zh.md) |

### M

| 名詞 | 定義 | 參見 |
|---|---|---|
| min hop（minimal hop，最小 hop） | 所有 node 的 `S` 分子取 `lcm`：能讓每個 node 每次呼叫都吐出整數幀（`hop / S`）的最小 hop。`analysis.py:397-401`。 | [ch05 §1.6](ch05_fractional_rates_and_min_hop_zh.md) |
| model zoo（模型庫） | `model_zoo/`：99 個註冊模型（conv、pool、layout、residual、RNN、up-sampling、語音網路、影像 backbone、pre-trained Demucs 與 GTCRN、23 個預期失敗的模型），測試套件用多組 hop 與隨機切塊串流它們。 | [ch15 §1.1](ch15_model_zoo_and_tests_zh.md) |

### N

| 名詞 | 定義 | 參見 |
|---|---|---|
| `N(T)` | 網路看過 `T` 個網路輸入幀後，某個 node 已吐出的幀數；由 `_pass_counts` 以 NumPy 向量在 `T = 0 .. T_max` 上模擬。window 鏈的封閉式為 `N(T) = max(0, ⌊(T − 1 − b)/S⌋ + 1)`。`analysis.py:189-271`。 | [ch06 §1.2](ch06_exact_fifo_semantics_zh.md)、[ch11 §1.1](ch11_analysis_counts_and_states_zh.md) |
| net-input frames（網路輸入幀） | 網路輸入（placeholder）的幀。`S`、`a`、`b`、`hop`、`T`、`rf`、`lookahead` 全都以這個單位計量。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md) |
| `node_copy` | `fx.Graph.node_copy(node, lookup)`：把原圖的一個 node 複製到串流圖，並用 `lookup`（`env`）轉換它的引數 node。所有不需改動的 node 以及 `_copy_with` 內部都用它。`builder.py:189, 235`。 | [ch02 §1.5](ch02_torch_fx_primer_zh.md)、[ch12 §1.5](ch12_builder_window_and_sync_zh.md) |
| `NodeInfo` | 逐 node 的分析紀錄：`time_dim`、`shape`、`dtype`、`spec`、`batch_dim`、`S`、`a`、`b`、`counts`（`N(T)`）、每次呼叫的幀數、`needs_sync`、`sync_surplus`、`states`，以及屬性 `rate`、`rf`、`lookahead`。`temporal.py:117-159`。 | [ch07 §2.4](ch07_pipeline_and_data_structures_zh.md) |

### P

| 名詞 | 定義 | 參見 |
|---|---|---|
| pad value（填補值，`−inf`） | FIFO 初始 left-padding 幀的值：conv / average pool / `F.pad` 為 `0`，max-pooling 為 `−inf`（輸入為負時補零會得到錯的最大值）。`temporal.py:38`。 | [ch06 §1.1](ch06_exact_fifo_semantics_zh.md) |
| placeholder | 網路輸入的 `fx` node（`op == "placeholder"`）；分析的根，`S = 1`、`a = b = 0`、`N(T) = T`。串流圖在它之後為每個 state 再加一個 placeholder。`analysis.py:113-115, 198-200`。 | [ch02 §1.2](ch02_torch_fx_primer_zh.md)、[ch10 §1.2](ch10_analysis_rf_pass_zh.md) |

### R

| 名詞 | 定義 | 參見 |
|---|---|---|
| rate（幀率） | `1/S`：node 每個網路輸入幀吐出的幀數（`1, 1/2, 3/2, …`）；報表的 `rate` 欄。`temporal.py:145-147`。 | [ch05 §1.1](ch05_fractional_rates_and_min_hop_zh.md) |
| receptive field（感受野，`rf`） | 一個輸出幀可能依賴的網路輸入幀數：`rf = b − a + 1`（Distill 的 `r_0`，式 2）；RNN 之後為 `inf`。這是 *理論* 感受野，串流緩衝必須完整涵蓋它。`temporal.py:149-155`。 | [ch03 §1.1](ch03_receptive_field_single_path_zh.md) |
| `register_pointwise` | 擴充用的掛鉤：把某個函式、method 名稱或 module 型別宣告為沿時間 pointwise，registry 就不再拒絕它（`register_handler` 則安裝自訂 handler）。`registry/core.py:76-90`。 | [ch09 §2.10](ch09_registry_op_handlers_zh.md) |

### S

| 名詞 | 定義 | 參見 |
|---|---|---|
| `S`（cumulative / effective stride，累積 / 有效步幅） | 每個輸出幀對應的網路輸入幀數，是 `Fraction`（stride-2 conv 之後為 `2`，stride-3 transposed conv 之後為 `2/3`）。即 Distill 的 effective stride。`temporal.py:129`。 | [ch03 §1.6](ch03_receptive_field_single_path_zh.md)、[ch05 §1.1](ch05_fractional_rates_and_min_hop_zh.md) |
| `ShapeProp` | 記錄每個 node 輸出 shape 與 dtype 的 `fx.Interpreter` 子類別。階段 1 透過 `_Prop` 跑三次（長度 `L`、第二個長度、batch `B+1`），`_Prop` 會指名失敗的 node。`axis.py:27-55`。 | [ch02 §1.4](ch02_torch_fx_primer_zh.md)、[ch08 §2.1](ch08_axis_tracking_zh.md) |
| `StateSpec` | 一個攜帶的 state：`name`、`owner`、`role`（`fifo`、`sync`、`tail`、`drop`、`hold`、`h`、`c`）、含 `'B'` / `'T'` 的符號 `shape`、`dtype`、`init_frames` / `init_value` / `init_tensor`、`steady_frames`、`max_frames`、`frame_numel`，以及 `bytes_steady` / `bytes_max`。`temporal.py:55-105`。 | [ch07 §2.3](ch07_pipeline_and_data_structures_zh.md)、[ch11 §1.2](ch11_analysis_counts_and_states_zh.md) |
| steady state（穩態） | warm-up 之後的狀態：在 `min_hop` 的倍數處，每個 `N_n(T)` 都是呼叫次數的仿射函數、斜率 `hop / S_n`，因此每個 state 大小與每次呼叫的 shape 都固定。在 `T_steady = T_max` 處讀取。`README.md:119-121`。 | [ch06 §1.6](ch06_exact_fifo_semantics_zh.md)、[ch11 §3.2](ch11_analysis_counts_and_states_zh.md) |
| `StreamizeResult` | `streamize()` 的回傳值：`forward_gm`、`flush_gm`、`state_specs`、`hop`、`min_hop`、`analysis`（即 `Report`）、`example_batch`、`time_dim`，加上 `init_state()` 與 `runner()`。`temporal.py:162-191`。 | [ch07 §2.5](ch07_pipeline_and_data_structures_zh.md) |
| `SYNC` node（同步節點） | 有兩個以上 *相異* 帶時間軸輸入的 node（residual `add`、channel 方向的 `cat`）。分析要求 `S` 相等，取聯集區間 `[min a_i, max b_i]`，吐出 `min_i N_i` 幀，並在幀數不同處插入 delay line。`registry/handlers/helpers.py:50-78` `elementwise_spec`。 | [ch04 §1.2](ch04_multipath_alignment_zh.md)、[ch12 §1.8](ch12_builder_window_and_sync_zh.md) |

### T

| 名詞 | 定義 | 參見 |
|---|---|---|
| tail state | transposed conv 的 overlap-add 累加器最後 `tau = max(k_eff − s, 0)` 幀，它們仍在等下一個輸入幀；以固定大小、不含 bias 的形式保存。`analysis.py:231-233`。 | [ch11 §1.4](ch11_analysis_counts_and_states_zh.md)、[ch13 §1.3](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| `tau` / `D` / `h`（transposed conv） | `tau = max(k_eff − s, 0)` 重疊尾巴；`D = p + max(0, s − k_eff)` 串流結尾被移除的幀數；`h = max(0, D − tau − op)` forward 路徑必須扣住的幀數。`analysis.py:101-105` `_convt_consts`。 | [ch05 §1.2](ch05_fractional_rates_and_min_hop_zh.md)、[ch11 §1.4](ch11_analysis_counts_and_states_zh.md) |
| `TemporalSpec` | handler 對一個 node 沿時間行為的描述：`kind`、`time_dim` / `out_time_dim`、`k_eff`、`s`、`pl`、`pr`、`pad_value`、`f`、`p`、`op`、`crop`、`kernel_index`、`batch_first`、`recipe_args`、`extra`，以及 `k_fwd` 屬性。`temporal.py:28-52`。 | [ch07 §2.2](ch07_pipeline_and_data_structures_zh.md)、[ch09 §1.1](ch09_registry_op_handlers_zh.md) |
| time axis（時間軸，`time_dim`） | 序列被切塊的那個維度。輸入由使用者指定（預設 `time_dim=-1`），其他 node 則以「唯一隨 `L` 改變大小的維度」找出；`LAYOUT` op 可能移動它（`out_time_dim`）。`axis.py:89-99`。 | [ch08 §1.1](ch08_axis_tracking_zh.md)、[ch07 §2.2](ch07_pipeline_and_data_structures_zh.md) |
| `T_max` | 幀數模擬的範圍：`max(4·hop, 2·⌈span⌉ + 2·hop, 64)` 向上取到 `hop` 的倍數，確保 warm-up 已結束且範圍是 hop 的倍數；`steady_frames` 在 `T_max` 處讀取。`analysis.py:386-387`。 | [ch10 §1.3](ch10_analysis_rf_pass_zh.md)、[ch11 §1.2](ch11_analysis_counts_and_states_zh.md) |

### U

| 名詞 | 定義 | 參見 |
|---|---|---|
| `UnsupportedOpError` | op 無法沿時間串流時拋出：未知的函式 / module、沿時間的 reduction、資料相依的 slice、雙向 RNN、非整數或非 nearest 的 upsampling 等。`errors.py:9-15`、registry 的各 handler。 | [ch09 §1.2](ch09_registry_op_handlers_zh.md)、[ch07 §2.6](ch07_pipeline_and_data_structures_zh.md) |

### V

| 名詞 | 定義 | 參見 |
|---|---|---|
| valid length（合法長度） | 讓模型與長度相關的 padding 與裁切都成為恆等運算的序列長度（Demucs：`L = 85 + 256·k`）。adapter 只在 valid length 下呼叫，並用 `length_step` 告訴軸追蹤它的週期。 | [ch16 §1.3](ch16_case_study_demucs_dns48_zh.md) |

### W

| 名詞 | 定義 | 參見 |
|---|---|---|
| warm-up（暖機） | 串流最初的幾次呼叫：FIFO 從 padding 長到穩態大小，輸出吐出的幀數少於 `hop / S`（前 `b` 個輸入幀什麼都不吐）。有些 state 會超過穩態大小（`max_frames > steady_frames`）。 | [ch06 §1.3](ch06_exact_fifo_semantics_zh.md) |
| working buffer（單次呼叫的工作緩衝） | 一次 steady-state `forward_gm` 呼叫 *期間* 同時存活的張量 storage 峰值 bytes；warm-up 後用 `_LiveTracker`（一個 `fx.Interpreter`）量測，view 不重複計算，並回報峰值發生的 node。`report.py:37-75`。 | [ch06 §1.7](ch06_exact_fifo_semantics_zh.md)、[ch14 §1.5](ch14_runner_and_report_zh.md) |

### Z

| 名詞 | 定義 | 參見 |
|---|---|---|
| `ZooEntry` | model zoo 的一筆紀錄：`name`、固定 seed 的 `build()`、`example_input()`、`time_dim`、`tags`，以及選項 `expect_error`、`batch_dim`、`hops`、`length_step`。由 `register(...)` 裝飾器建立。`model_zoo/__init__.py:11-21`（`ZooEntry`）、`:34-41`（`register`）。 | [ch15 §1.2](ch15_model_zoo_and_tests_zh.md) |

## 下一頁

[← 回大綱](table_of_content_zh.md) — 課程到此結束。這些名詞背後的公式請見[附錄 A](appendix_a_formula_cheatsheet_zh.md)。
