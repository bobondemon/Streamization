# 第 18 章 — 限制、roadmap 與擴充方式

[← 回大綱](table_of_content_zh.md) · English: [ch18_limitations_roadmap_and_extending.md](ch18_limitations_roadmap_and_extending.md) · 下一章：[第 19 章 — Lookahead 與 latency](ch19_lookahead_vs_latency_label_shift_zh.md)

## 目標

* 理解 library **為什麼** 拒絕每一個 op —— 分成三組：需要整條序列、破壞被追蹤的時間軸、v1 尚未實作。
* 把 `README.md` 的四條「Notes / limitations」讀成第 6–13 章設計的必然結果。
* 對每一項 roadmap，知道要改 *本 repo* 的哪些函式。
* 自己擴充 library：`register_pointwise`、一個真正能跑的 `register_handler`（重用內建的 recipe），以及新增一種全新 `Kind` 的檢查清單。

先備知識：[第 7 章](ch07_pipeline_and_data_structures_zh.md)（三種例外）、[第 8 章](ch08_axis_tracking_zh.md)（長度探測與 `_check`）、[第 9 章](ch09_registry_op_handlers_zh.md)（`NodeCtx`、handler 表）、[第 11](ch11_analysis_counts_and_states_zh.md)–[13 章](ch13_builder_rnn_convt_upsample_crop_zh.md)（一種 `Kind` 在 analysis 與 builder 各需要什麼）。

## 1. 觀念

### 1.1 op 被拒絕的三種理由

`registry.py` / `axis.py` 裡的每一個拒絕都是三句話之一。前兩句是 *數學上的*（在第 6 章的 FIFO 語意下，任何實作都不可能 exact）；第三句是 *工程上的*（還沒有人寫 handler / builder recipe）。

**(a) op 需要整條序列（或未來）。** 輸出幀 `j` 依賴任意遠的未來幀，不存在有限的 lookahead `b`，`streamize` 只能拒絕：

* *沿時間的 attention*（`nn.MultiheadAttention`、時間在 key 軸的 `F.scaled_dot_product_attention`、`TransformerEncoder*`）：每個 query 都看所有 key，包含未來的。融合的 op 本身在沒有任何一幀去看別的幀時是接受的：時間在 q、k、v 的 batch 維（幀內的 attention），或只在 q 的 query 軸、key / value 不帶時間（固定的 memory）；這時 `is_causal=True` 與 `dropout_p > 0` 仍然拒絕，因為 causal mask 錨定在第 0 幀，而 dropout 即使在 eval 也是隨機的。沿時間的 self-attention 若 `attn_mask` 表明 attention 是有界的，也會接受：見下一節。
* *沿時間的 softmax / normalisation / reduction*（`F.softmax(dim=time)`、`x.mean(dim=time)`、`x.abs().max()`、時間不在 batch 維的 `GroupNorm` / `InstanceNorm`、`F.normalize`、`torch.norm`、`cumprod`）：幀 `j` 的值被所有幀的統計量除過、或累加了所有幀。（沿時間的 `cumsum` 是例外：它是因果的，以 `Kind.SCAN` 帶一個 accumulator frame 串流，見 E3；`CumulativeMean` 與 `CumulativeLayerNorm` 就建立在它上面。）
* *adaptive pooling*（`AdaptiveAvgPool*`）：kernel 大小是 `ceil(L / out)`，即依賴總長度。
* adapter 裡的 *全訊號統計量*（`x / x.std()`）與 *training mode 的 BatchNorm*：整條時間軸的統計量 —— README「Streamizing your own backbone」要你把它們移到 module 外 / 呼叫 `.eval()`。
* 沿時間的 *bidirectional RNN*：反向那一路從最後一幀開始。（沿別的軸就沒問題：dual-path 模型的 intra-frame RNN 沿頻率跑、時間摺進它的 batch 維，可以逐幀串流。）
* *不是幀索引的位置*：`arange(L)` 本身是幀 `j` 的絕對位置 `j`，chunk 並不知道它，但它是因果的 — 就是已送入幀數的累加 — 所以 `streamization/positions.py` 能串流它（§1.3）。長度的其他函數不會被改寫，會更早就被攔下（動態長度只能餵 `view/reshape/expand`）：`arange(1, L + 1)`、`arange(L - 1, -L, -1)`，以及所有兩兩偏移 `j − i` — 一個時間在兩維上的 `(L, L)` 矩陣，除非它是帶狀的 attention mask。
* *沿時間的 flip / roll / sort / topk / diff、沿時間的 `fft`*：都是一次重排或轉換整條時間軸。
* *沿時間的 circular 左 pad*：它複製序列最後幾幀，所以第一個輸出要等到序列結束。

**(b) op 破壞被追蹤的時間軸。** Library 需要每個 tensor 都有一個「是時間」的維度（第 8 章）。這些 op 打破這個不變量，`S / a / b` 根本無法定義：

* *把時間 flatten 併掉*（`(B, C, T)` 上的 `nn.Flatten(1)`）：變動的維度大小變成 `C·T`；LAYOUT 規則期望 `L → L`，`_check` 失敗（`(1, 2, 20)` 的輸入得到 `time length 20 -> 40`，§3.1）。
* *沿時間的 Linear*（`nn.Linear(T, ·)`）：權重把序列長度寫死；2L 探測直接讓它崩潰。
* *沿時間的 `cat` / `stack`*：同一個幀索引得同時出現在兩個位置。
* *strided time slice* `x[..., ::2]`：純 decimation 原則上可串流，但 stride 相對 chunk 邊界的相位沒有被追蹤 —— 改用 `MaxPool1d(1, stride)`（第 17 章 §1.4）。
* *絕對前綴* `x[..., :c]`：`c` 之後的幀必須永遠 *丟棄*，這是整條序列的全域性質；只有 `x[..., :-c]`（固定延遲，CROP_TAIL）是區域運算。
* *後綴* `x[..., -c:]`：「最後 `c` 幀」要等序列結束才知道（E1）。
* *整數索引* `x[:, 0]` 直接把時間軸拿掉。
* *動態 slice 邊界* `x[..., :y.shape[-1]]` 與 *流進 tensor op 的資料相依整數*：分析是靜態的；每個 chunk 都變的長度無法決定一個 op 的視窗。同理 *沿時間收縮的 matmul*、*tensor / boolean 索引*、`item()`、`tolist()`、`numpy()`。

**(c) v1 尚未實作。** 可串流，但缺 handler / builder recipe：

* `ceil_mode=True` pooling —— 輸出數用 `ceil` 而非 `floor`，最後一個視窗可能不完整，需要特別的 flush 規則。`count_include_pad=False` *且* 有時間 padding 的 `AvgPool` —— 首尾視窗的除數與中間不同（可精確改寫的練習，E2）。
* `linear` / `bilinear` interpolation —— 分數 rate 的 window op（roadmap）。`reflect` / `replicate` padding（`F.pad`、pad module、conv 的 `padding_mode`）—— pad 的值是 *幀的複本*，所以是帶 lookahead 的 window op（roadmap）；circular 的左 pad 屬於 (a) 組。
* 沿時間的 `stft` / `istft` —— 分幀加逐幀 FFT，以及 overlap-add 回去：狀態有界的 window op（`center=True` 會多一個 reflect pad）。
* 帶 `output_size` 的 `ConvTranspose`、`*Cell` module（改用 `nn.LSTM/GRU/RNN`）、`split/chunk/unbind`、`einsum`、`bmm`、`gather/scatter`、`repeat/tile`、`PixelShuffle`，以及任何 *未知* op：未知的 leaf module 即使形狀相符也 **不** 假設為 pointwise（`registry/core.py:146-147`），錯誤訊息會提示你若它是 pointwise 就呼叫 `register_pointwise`。

*In-place 寫入*在這一切之前處理（`streamization/inplace.py`，第 7 章），只有無法表達成資料流時才拒絕：透過另一個 tensor 讀到它（view、detach、被寫 view 的 base），寫進模型會讀的模組狀態（每個 chunk 都會再寫一次；`x * self.p.clamp_(0)` 這種冪等寫入也一樣，請改寫成 `self.p.clamp(0)`），或是 trace 成 out-of-place 之後 dtype 會改變的 `+=`。還剩兩個盲點，都是 graph 本身看不到的：呼叫端自己用 `fx.symbolic_trace` trace 的圖裡的 `+=`（圖裡只剩普通的 `add`；請改傳 `nn.Module`），以及 leaf module 內部繞過 version counter 的寫入（`x.data`、numpy）。

`GroupNorm` / `InstanceNorm` 屬於 (a)：它們對每個 sample 沿 `(C, T)` / `T` 做 normalise。因此 handler（`pointwise.py` 的 `_per_sample_norm`）只在時間*就是* batch 維時放行——把 frame 折進 batch，或 time-major 的排列——這時每個 frame 自成一個 sample，op 對時間是逐點的。注意：PyTorch 的 `InstanceNorm1d(affine=True)` 在空 batch 上會崩潰，而有 lookahead 的串流在 warm-up 時會餵出空 batch；請用 `affine=False` 或 `GroupNorm(C, C)`。

### 1.2 「Notes / limitations」解讀（`README.md:356-365`）

1. **「Exact」是 `allclose`，不是 bit-exact。** Streaming graph 呼叫 *同樣的* kernel（`StreamConv`、`StreamPool`，第 12 章），但每個 chunk 的 tensor 長度不同，PyTorch 可能依長度挑不同演算法（blocking / 向量化），結果可在 1e-7 等級出現差異。§3.3 顯示 `5.96e-08`。
2. **Warm-up 期間 shape 會變。** FIFO 從 `pl` 幀開始（第 6 章）；在 `N(T)` 變成仿射之前，每次呼叫的輸出長度都在變。Warm-up 之後 *且* hop 是 `min_hop` 的倍數時，每個 tensor 長度固定 —— roadmap 的靜態 graph 就是利用這點。
3. **只有一個帶時間軸的輸入。** `run_shape_props` 只沿時間延長 `args[0]`（`axis.py:139`），`analyze` 把唯一帶 `extra["placeholder"]` 的 placeholder 當 `input_name`（`analysis.py:393`）。
4. **分數 rate 路徑上的區間是 superset。** `_pass_rf` 以區間 `[a, b]` 傳播（`analysis.py:133-150`）。沿整數 stride 區間裡每一幀都真的被用到（第 17 章的 autograd 測試），但經過 `ConvTranspose` 或 `Upsample` 後，不同輸出相位用的是區間的不同子集，報表給的是聯集。

### 1.3 Roadmap：每一項在本 repo 需要什麼（`README.md:367-379`；PT2E 相關項目在 `docs/pt2e_zh.md` 的「Roadmap」）

* **靜態 shape 的 steady-state graph** — 已實作。`specialize`（`steady.py:166-254`）用 `fx.Interpreter` 在 steady state 跑一次 forward graph，把每個 python 整數節點換成它的值，移除變成 no-op 的 `narrow` / `pad` / `cat` 成員與為空的 state；`warm_up`（`steady.py:107-135`）找出到達這個狀態前的呼叫次數。`SteadyRunner`（`runner.py:64`）先用動態 graph 跑暖機再切換。暖機本身也已實作（`static_warmup=True`）：`specialize` 把每個暖機呼叫凍結在它之前的 state（`WarmupGraph`，`steady.py:38`），並保留所有 state 作為輸出，因為暖機呼叫會把一開始為空的 state 填滿；lower 後的部署除了 flush 以外不再需要 eager graph。尚未處理的是靜態的 flush graph。
* **Linear / bilinear interpolation。** Nearest upsample 是 `Kind.UPSAMPLE`（`S/f`、`a −= (f−1)/f·S`、`b` 不變）。Linear interpolation 每個輸出相位還要多讀 *下一個* 輸入幀，所以是分數 rate 的 window op：`S' = S/f`、`b' = b + S`（一幀 lookahead），builder 需要類 CONVT 的規則（跨呼叫保留一幀輸入的固定 tail、flush 時複製最後一幀）。要放寬的是 `upsample_spec`（`registry/handlers/resample.py:58-59`）的 mode 檢查。
* **Reflect / replicate padding。** `reflect` 的左 pad 複製幀 `1..pl` —— 所以最前面的輸出依賴 anchor *之後* 的幀（lookahead `pl`），右 pad 複製最後幾幀，只有 flush 知道。因此它是帶 `pl` lookahead 與特殊 flush 的 WINDOW；今天由 `_pad_spec`（`registry/handlers/window.py:166-170`）拒絕。`circular` 需要 *整條* 序列（它的左 pad 是最後幾幀），留在 (a) 組；它的錯誤訊息寫 "not streamable"。
* **純因果 / block-wise attention（帶 KV cache）。** *有界視窗* attention 已經完成，而且不需要新的 `Kind`：`WindowAttention`（`ops/attention.py`）就是 `F.pad` 加 `Tensor.unfold`（一個 `past + future + 1` 幀的 WINDOW），softmax 作用在視窗維，所以第 `i` 幀看第 `i − past .. i + future` 幀，state 是最近 `past + future` 幀的 key / value，lookahead 是 `future`。補出來的格子用一個跟 key 一樣開視窗的 `valid` channel 遮掉，因為零 key 會搶走 softmax 的權重。仍然拒絕的：`past = None`（純因果：精確，但 cache 隨序列變長，沒有有界的 state 可給）、沒有 mask、或 mask 不是有界帶狀的沿時間融合 `scaled_dot_product_attention`（見下文）、block-wise mask（不是平移不變，只在 chunk 為 block 的倍數時成立，也就是 `length_step`）。需要「幀計數器」state 的絕對 / 旋轉位置編碼已經完成（下一項）。只有無界 cache 才需要新的 `Kind`（例如 `ATTN`）。

  帶狀 mask 的融合 op 會在分析之前改寫成這個視窗（`streamization/sdpa_rewrite.py`，由 `streamize()` 在 `normalize_exported` 之後執行）。手刻的滑動視窗（`arange`、比較運算）、最大長度 buffer 的切片（`self.band[:T, :T]`，經 `torch.export`）、或 ALiBi 這類相對位置 bias（float mask，每個 head 不同），都只是長度的函數。若 mask 的子圖從不讀取輸入的*值*，就單獨在幾個長度下求值，它必須是同一條 Toeplitz 帶 `bias[j − i]`：每個長度都一樣，而且 offset 0 沒有被遮掉。這樣它就精確等於 `window_attention(q, k, v, past, future, bias=..., scale=...)`。帶的位置是在至少四倍於其範圍的長度下找出來的，所以純因果（`tril`）會被認出是無界的，而不是一個很寬的視窗。是 `(T, T)` 但不是這種帶的 mask，會在 SDPA node 上連同原因一起被拒絕（「not a band」、「not a bounded band」、「does not let a frame attend to itself」）；被自身計算以外的 op 原地寫入的 mask 也一樣，因為單獨求值看不到那次寫入。帶狀 mask 的 `nn.MultiheadAttention` 經 `torch.export` 可以串流（fx 會把這個 module 當成 leaf，因而拒絕）：改寫之後，它的 out-projection 仍以 *time-major* 把時間摺進 batch，`(T, B, E) -> (T·B, E)`，再用 `view` 摺回來。第 `t·B + b` 個 row 是第 `b` 筆的第 `t` 幀，所以摺疊與反摺疊之間的 row 就跟 dual-path RNN 的 batch-major 摺疊一樣是逐幀的，而 `c` 幀的 chunk 就是 `c·B` 個 row。`_fold_spec`（`registry/handlers/shape.py`）接受 batch 維在時間的任一側，並把順序記在 `extra["fold_major"]`；`_propagate_fold`（`axis.py`）把它沿著整個區域傳下去、拒絕混用兩種順序的 op，而反摺疊必須還原摺疊時的順序（zoo 條目 `mha_time_major_banded`、`bad_fold_order_swapped`、`bad_mixed_fold_orders`）。
* **絕對位置與 RoPE** — 已完成，而且不需要新的 `Kind`。幀索引 `j` 是因果的：它是幀 `j` 之前的幀數，也就是 1 的累加。`positions_as_frame_index`（`streamization/positions.py`）在 SDPA 改寫之後執行，把 `T` 是時間長度的 `arange(0, T, 1)` 改寫成 `cumsum(ones_like(x 只留時間軸, int64), 0) - 1`，並把不依賴輸入的張量的切片 `table[..., :T]` 改寫成 `index_select(table, dim, <那個索引>)`。這個 cumsum 就是 ch11 的 SCAN，accumulator 是 int64，所以計數器在任何串流長度下都精確（float32 的計數器到 2²⁴ 幀就停了），之後的一切都是普通 op：`sin` / `cos`、和逆頻率做的 `outer` 積、旋轉 `q·cos + rotate_half(q)·sin`、`Embedding`（`lookup_spec`，`registry/handlers/pointwise.py`）。`T` 是哪個張量的長度，絕不用猜的：直接的 `y.size(d)` 會指名它；`torch.export` 為中間長度寫出的整數運算，則必須和 export 替該張量 shape 記下的符號式完全相同（只在探測長度下碰巧相等的長度，例如偶數 `T` 時的 `T // 2 * 2`，會被拒絕）。計數器不讀任何值，所以分析不會像真正的 SCAN 那樣把 receptive field 擴成 `a = −inf`。被原地寫入的索引也能串流（`streamization/inplace.py` 先執行，把寫入變成資料流）。有三種情況不改寫：在 `torch.export` 圖裡寫回表格的切片（`index_select` 只會寫進副本）、用來建 attention mask 的 `arange`（SDPA 改寫會先把它當帶狀讀，SDPA handler 會說明它用不了的 mask），以及時間被摺進 batch 的那一維 — 它的列索引不是位置。注意這裡「精確」的意思：位置會隨串流增長，所以用短片段訓練的模型會看到從沒看過的位置，而 float32 的大角度會失去精度 — offline 與串流一模一樣，所以串流仍等於 offline 模型，但 offline 模型本身在長串流上可能變差。zoo 條目在 `model_zoo/positions.py`；`tests/test_positions.py` 涵蓋 token 輸入、超過 2²⁴ 的計數器，以及各種拒絕。
* **多個帶時間軸的輸入。** `_time_inputs`（`analysis.py:88-99`）已經會收集一個節點的多個輸入，但 placeholder 的處理假設只有一個（`registry/core.py:133-137`、`analysis.py:393`、`wrappers.py:110-112`），`StreamRunner.feed` 也只吃一個 chunk。每個額外輸入需要自己的 `S = 1` anchor，加上第一次合流處的 SYNC。
* **分數 rate 路徑上的精確 receptive-field 集合。** 把區間 `[a, b]` 換成逐輸出相位的集合（stride-`s` 的 CONVT 有 `s` 個區間）；`Report.receptive_field` 同時報聯集與各相位。
* **window 範圍的量化統計量，以及 int8 state**（PT2E 之下尚未完成的項目；`docs/pt2e.md`）。在 `W` 幀的有限 window 上取的動態 scale 或 observer 統計量，就是 window 上的 reduction — sliding 為 `WINDOW(k=W, s=1)`、block-wise 為 `WINDOW(k=W, s=W)` — 所以它的 `[a, b]`、lookahead 與 FIFO 直接由第 3 / 6 章得出；目前整個 tensor 的形式由 `_dynamic_per_tensor`（`registry/handlers/quant.py:96-101`）拒絕，moving-average observer 由 `_observer`（`registry/handlers/quant.py:238-250`）拒絕。running 統計量則是因果的遞迴 state（`a = −inf`，和 RNN 一樣）。另外，量化 graph 的 FIFO 存的是 dequantize 後的 float 幀；把 state 移到 `dequantize` 之前就能存 int8，keeping buffer 降為四分之一。

## 2. 程式碼在哪裡

所有拒絕點，依 pipeline 順序（未標記者皆為 `UnsupportedOpError`；AT = `AxisTrackingError`，AL = `AlignmentError`）：

| 階段 | 程式碼 | 拒絕什麼 |
|---|---|---|
| shape 探測 | `axis.py:34-41` `_Prop.run_node` | AT：任何在 `2L` 或 `B+1` *崩潰* 的 op（`Linear(T, ·)`） |
| 時間軸推斷 | `axis.py:89-99` `_varying_dim` | AT：rank 隨 `L` 改變；超過一個維度隨之變動 |
| 動態整數 | `axis.py:261-262`、`:274-284` | 由 `size(time)` 導出的整數餵給 view/reshape/expand/整數算術以外的東西 |
| RNN 最終 state | `axis.py:340-343` | `output` 以外的任何 `h_n` / `c_n` 消費者 |
| 長度檢查 | `axis.py:211-223` `_expected_out_len`、`:225-255` `_check` | AT：spec 的 `L → L'` 不符其 `Kind` 規則（`flatten`、寫錯的 handler，§3.3） |
| 禁止表 | `registry/handlers/names.py:61-73` `_FORBIDDEN_FNS`、`registry/handlers/names.py:74-79` `_FORBIDDEN_METHODS`、`registry/handlers/names.py:80-94` `_FORBIDDEN_MODULES` | attention、adaptive pool、fft/stft、sort/topk、split/chunk、`*Cell`、reflect/replicate/circular pad … |
| 帶 `dim` 的 op | `registry/handlers/names.py:48-59` 表 → `_dim_op` `registry/handlers/pointwise.py:26-50` | 沿時間的 reduction / softmax / flip / roll / cumprod / cat / stack；`dim=None` 的 reduction |
| conv | `registry/handlers/window.py:31-32`、`:239-240`、`:260`、`:265`、`:274-275` | `padding_mode != 'zeros'`、帶 stride 的 `'same'`、時間軸在 weight 上 |
| pooling | `registry/handlers/window.py:100-111` `_pool_params`、`:124-125`、`:146-147` | `ceil_mode`、`count_include_pad=False` + padding、`return_indices` |
| pad | `registry/handlers/window.py:164-172` `_pad_spec` | 動態數量、沿時間的非 constant mode、負 pad |
| convT / upsample | `registry/handlers/resample.py:27-28`、`registry/handlers/resample.py:55-65` `upsample_spec` | 明確 `output_size`、明確 `size`、非 nearest mode、非整數倍率 |
| RNN | `registry/handlers/recurrent.py:19-31` `_rnn_module` | bidirectional、時間軸不在 module 預期的位置、非常數 `h0` |
| getitem | `registry/handlers/shape.py:27-28`、`:531-534`、`:558-580` | tensor/bool 索引、整數索引、動態邊界、stride、`[..., -c:]`、`[..., :c]`、start+stop |
| linear / matmul / norms | `registry/handlers/pointwise.py:110-111` `_linear`、`registry/handlers/pointwise.py:123-131` `_matmul`、`registry/handlers/pointwise.py:252-253` `_batchnorm`、`registry/handlers/pointwise.py:275-276`、`registry/handlers/pointwise.py:287-288` `_layernorm_*`、`registry/handlers/pointwise.py:317-318` `_softmax_module`、`registry/handlers/pointwise.py:327-328` `_glu_module` | 沿時間收縮；training BN；normalise / split 的維度含時間 |
| elementwise | `registry/handlers/helpers.py:58`、`registry/handlers/helpers.py:63`、`registry/handlers/helpers.py:73` `elementwise_spec`；`registry/handlers/helpers.py:40` `single_time_input`；`registry/handlers/context.py:47` `in_time` | AT：時間軸遺失 / 未對齊；常數輸入沿時間變動；直接消費 tuple |
| in-place 寫入 | `streamization/inplace.py` `out_of_place`（分析之前） | 透過另一個 tensor 讀到的寫入、寫進會被讀的模組狀態；會被 fx 升型的 `+=`；在另一個長度或 batch 下不同、或無法確認的別名 |
| 未知 op | `registry/core.py:141-158` `extract` | 未知 module / function / method →「use `register_pointwise()`」 |
| rate / builder | `analysis.py:124-127`；`builder.py:184`、`builder.py:189`、`:397`、`registry/handlers/resample.py:55` | AL：SYNC 輸入的 `S` 不同；某 `Kind` 沒有 recipe；functional `conv2d(padding='same')`；未知 `recipe_args["type"]` |

拒絕語料庫 `model_zoo/unsupported.py`（26 個，由 `test_zoo_model_errors` 驗證，`tests/test_model_zoo.py:23-27`）；「錯誤」欄與節點名稱由 §3.1 最後那段程式碼印出：

| 模型 | 行 | 錯誤 | 在哪個節點 / 為什麼 |
|---|---|---|---|
| `bad_softmax_over_time` | `builder.py:15` | `UnsupportedOpError` | `softmax`：`_dim_op`，`dim=-1` 是時間 (a) |
| `bad_mean_over_time` | `:23` | `UnsupportedOpError` | `mean`：`_dim_op`，`dim=2` 是時間 (a) |
| `bad_global_reduction` | `:28` | `UnsupportedOpError` | `max_1`：對所有維度 reduction (a) |
| `bad_bidirectional_gru` | `registry/handlers/context.py:20` | `UnsupportedOpError` | `g`：`_rnn_module` bidirectional (a) |
| `bad_maxpool_ceil_mode` | `wrappers.py:34` | `UnsupportedOpError` | `body_0`：`_pool_params` ceil_mode (c) |
| `bad_avgpool_count_include_pad` | `:50` | `UnsupportedOpError` | `body_0`：`_pool_params`（c，見 E2） |
| `bad_linear_interpolation` | `:55` | `UnsupportedOpError` | `body_0`：`upsample_spec` mode (c) |
| `bad_attention` | `registry/handlers/context.py:47` | `UnsupportedOpError` | `att`：`_FORBIDDEN_MODULES` (a) |
| `bad_flatten_time` | `wrappers.py:61` | `AxisTrackingError` | `body_1`：`Linear(40, 3)` 在 `2L` 崩潰 (b) |
| `bad_linear_over_time` | `:82` | `AxisTrackingError` | `body_0`：`Linear(20, 20)` 在 `2L` 崩潰 (b) |
| `bad_groupnorm` | `wrappers.py:76` | `UnsupportedOpError` | `body_1`：`_FORBIDDEN_MODULES` (a) |
| `bad_adaptive_pool` | `registry/handlers/context.py:79` | `UnsupportedOpError` | `body_0`：`_FORBIDDEN_MODULES` (a) |
| `bad_strided_time_slice` | `:97` | `UnsupportedOpError` | `getitem`：step ≠ 1 (b) |
| `bad_time_prefix_slice` | `wrappers.py:91` | `UnsupportedOpError` | `getitem`：`[..., :5]` (b) |
| `bad_batchnorm_training` | `:107` | `UnsupportedOpError` | `bn`：`_batchnorm` training (a) |
| `bad_cat_along_time` | `:122` | `UnsupportedOpError` | `cat`：`_dim_op(is_cat)` (b) |
| `bad_unknown_op` | `:127` | `UnsupportedOpError` | `cummax`：未知 function (c) |
| `bad_final_hidden_reuse` | `registry/handlers/helpers.py:40` | `UnsupportedOpError` | `transpose`：消費 RNN 最終 state (a) |
| `bad_lstm_cell` | `:145` | `UnsupportedOpError` | `getitem`：`x[:, 0]` 拿掉時間 —— 根本沒走到 `GRUCell` (b/c) |
| `bad_rnn_over_folded_time` | `:157` | `UnsupportedOpError` | `g`：`_framewise_rnn`，RNN 的序列維就是摺疊的 batch⊗time 維 (b) |
| `bad_folded_output` | `:172` | `UnsupportedOpError` | `output`：回傳摺疊的 tensor，它的 chunk 無法串接回去 (b) |
| `bad_folded_sync` | `:178` | `UnsupportedOpError` | `add`：摺疊 tensor 上的 delay line（analysis，pass 2） (b) |
| `bad_rnn_over_time_major_fold` | `:194` | `UnsupportedOpError` | `g`：同 `bad_rnn_over_folded_time`，但 row 是 time-major 的 `(t, b)` (b) |
| `bad_conv_over_time_major_fold` | `:209` | `UnsupportedOpError` | `c`：`_propagate_fold`，沿摺疊 row 的 window op (b) |
| `bad_fold_order_swapped` | `:225` | `UnsupportedOpError` | `reshape_1`：`_fold_spec`，把 time-major 摺疊當成 `(B, T)` 摺回 (b) |
| `bad_mixed_fold_orders` | `:235` | `UnsupportedOpError` | `add`：`_propagate_fold`，把 batch-major 與 time-major 摺疊相加 (b) |

通用的禁止 handler 很小 —— 只在有帶時間軸的輸入時才觸發，所以同一個 op 用在常數上仍然允許：

```python
# streamization/registry/handlers/helpers.py:91-96
def forbidden(reason: str) -> Callable:
    def h(ctx: NodeCtx) -> TemporalSpec:
        if not ctx.time_args():
            return const_spec(ctx)
        raise ctx.err(reason)
    return h
```

Pooling 的兩個 (c) 拒絕放在 module 與 functional 形式共用的 helper 裡：

```python
# streamization/registry/handlers/window.py:100-111
def _pool_params(ctx, kind, nd, ki, kernel, stride, padding, dilation, ceil_mode, count_include_pad):
    if isinstance(stride, (tuple, list)) and len(stride) == 0:
        stride = None                   # ATen's "same as kernel_size"
    k = ntuple(kernel, nd)[ki]
    s = ntuple(kernel if stride is None else stride, nd)[ki]
    p = ntuple(padding, nd)[ki]
    d = ntuple(dilation, nd)[ki]
    if ceil_mode:
        raise ctx.err("ceil_mode=True pooling is not supported in v1")
    if kind == "avg" and not count_include_pad and p > 0:
        raise ctx.err("AvgPool with count_include_pad=False and time padding > 0 is not supported in v1")
    return k, s, p, d
```

`classify_graph` 的兩條 graph 層級規則不綁定單一 op：帶 `dyn_time` 的整數只能流到 `_DYN_OK_METHODS` / `_DYN_OK_FUNCTIONS`（`view`、`reshape`、`expand`、`new_*`、`size`、`torch.reshape`）、整數算術或 `output`（`axis.py:274-284`）；標記 `final_state` 的 `getitem` 結果（RNN 的 `h_n` / `c_n`，`registry/handlers/shape.py:32`、`:35`）只能被 `output` 消費（`axis.py:340-343`）。

兩個擴充點。兩者都註冊在最上層的 `P_USER` band，所以註冊的型別會贏過它自己或其父類別的內建（或禁止）項目（第 9 章 §2.10）：

```python
# streamization/registry/core.py:56-90
def _register(reg: Registry, target, handler: Callable, priority: int) -> None:
    """File `target` under the table its type calls for.

    A tuple of nn.Module subclasses is a module entry, not a function one: the module table
    stores tuples itself (the unary-activation sweep is one), so `(A, B)` must not fall
    through to the function table, where it could never match.
    """
    if isinstance(target, str):
        reg.method(target, handler, priority=priority)
    elif _is_module_target(target):
        reg.module(target, handler, priority=priority)
    else:
        reg.function(target, handler, priority=priority)


def _is_module_target(target) -> bool:
    ts = target if isinstance(target, tuple) else (target,)
    return bool(ts) and all(isinstance(t, type) and issubclass(t, nn.Module) for t in ts)


def register_pointwise(target, *, priority: int = P_USER):
    """Declare a function / method name / module type pointwise along time.

    Accepts a tuple of module types too. Returns `target`, so it also works as a decorator:

        @register_pointwise
        class Swish(nn.Module): ...
    """
    _register(REGISTRY, target, elementwise_spec, priority)
    return target


def register_handler(target, handler: Callable, *, priority: int = P_USER) -> None:
    """Bind `handler(ctx) -> TemporalSpec` to a function, a method name or a module type."""
    _register(REGISTRY, target, handler, priority)
```

`handler_for(target)` 是 `register_handler` 的 decorator 形式；`scoped()` 會把區塊內的所有註冊還原 —— 下面的範例都用它，讓每一節都從乾淨的 registry 開始。

## 3. 手算範例

以下程式碼依序在同一個 Python session 裡執行（從 repo 根目錄）。`warnings.simplefilter("ignore")` 只是讓輸出乾淨；import `model_zoo` 會註冊所有模型。`trace_with_leaves` 用自訂的 `fx.Tracer` 把我們自己的 module type 保留為 leaf —— 一般的 `symbolic_trace` 會 *穿透* 它們，而它們的內容（`sigmoid`、`F.pad`、`F.avg_pool1d`）本來就能串流。§3.2、§3.3 的 `register_*` 會修改全域的表，只影響這個 session：

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from streamization import streamize, UnsupportedOpError, AxisTrackingError
from streamization.registry import (register_pointwise, register_handler, register_recipe,
                                    single_time_input, const_spec, window_spec, EmitCtx, scoped)
from streamization.temporal import TemporalSpec, Kind
from streamization.runner import verify_equivalence
from model_zoo import by_name

def trace_with_leaves(model, *leaf_types):
    class T(fx.Tracer):
        def is_leaf_module(self, m, qualname):
            return isinstance(m, leaf_types) or super().is_leaf_module(m, qualname)
    return fx.GraphModule(model, T().trace(model))
```

### 3.1 三個錯誤、三個階段

```python
from model_zoo import by_name
for name in ["bad_softmax_over_time", "bad_flatten_time", "bad_final_hidden_reuse"]:
    e = by_name(name)
    try:
        streamize(e.build(), e.example_input(), time_dim=e.time_dim)
    except (UnsupportedOpError, AxisTrackingError) as err:
        print(f"{name:28s} {type(err).__name__:18s} {err}")
```

```
bad_softmax_over_time        UnsupportedOpError node 'softmax': operates along the time axis (not streamable)
bad_flatten_time             AxisTrackingError  node 'body_1': fails when the sequence length changes (RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x80 and 40x3))
bad_final_hidden_reuse       UnsupportedOpError node 'transpose': consumes the final RNN state 'getitem_1' (only the graph output may)
```

三個不同的偵測器分別觸發：registry handler（`_dim_op`，`registry/handlers/pointwise.py:51`）、`2L` shape 探測（`axis.py:41` —— 注意節點是 *Linear* 而不是 `Flatten`：`(1, 80)` 已塞不進 `40 × 3`），以及 `classify_graph` 的 graph 層級規則（`axis.py:343`）。若沒有那個 `Linear`，單獨的 `Flatten` 會改由長度檢查攔下 —— 下面第一行驗證這點；接著對 zoo 裡全部 27 個拒絕模型印出例外型別與出錯的節點（§2 的表）：

```python
from model_zoo import Seq, ZOO, unsupported
try:
    streamize(Seq(nn.Flatten(1)), torch.randn(1, 2, 20))
except AxisTrackingError as err:
    print(type(err).__name__, err)
for e in ZOO:
    if e.name not in vars(unsupported):                         # the entries of model_zoo/unsupported.py
        continue
    try:
        streamize(e.build(), e.example_input(), time_dim=e.time_dim, batch_dim=e.batch_dim)
        print(e.name, "streamed?!")
    except (UnsupportedOpError, AxisTrackingError) as err:
        print(f"{e.name:30s} {type(err).__name__:18s} {err.node}")
```

```
AxisTrackingError node 'body_0': time length 20 -> 40 does not match the layout rule (expected 20)
bad_softmax_over_time          UnsupportedOpError softmax
bad_mean_over_time             UnsupportedOpError mean
bad_global_reduction           UnsupportedOpError max_1
bad_bidirectional_gru          UnsupportedOpError g
bad_maxpool_ceil_mode          UnsupportedOpError body_0
bad_avgpool_count_include_pad  UnsupportedOpError body_0
bad_linear_interpolation       UnsupportedOpError body_0
bad_attention                  UnsupportedOpError att
bad_flatten_time               AxisTrackingError  body_1
bad_linear_over_time           AxisTrackingError  body_0
bad_groupnorm                  UnsupportedOpError body_1
bad_adaptive_pool              UnsupportedOpError body_0
bad_strided_time_slice         UnsupportedOpError getitem
bad_time_prefix_slice          UnsupportedOpError getitem
bad_batchnorm_training         UnsupportedOpError bn
bad_cat_along_time             UnsupportedOpError cat
bad_unknown_op                 UnsupportedOpError cummax
bad_final_hidden_reuse         UnsupportedOpError transpose
bad_lstm_cell                  UnsupportedOpError getitem
bad_rnn_over_folded_time       UnsupportedOpError g
bad_folded_output              UnsupportedOpError output
bad_folded_sync                UnsupportedOpError add
bad_rnn_over_time_major_fold   UnsupportedOpError g
bad_conv_over_time_major_fold  UnsupportedOpError c
bad_fold_order_swapped         UnsupportedOpError reshape_1
bad_mixed_fold_orders          UnsupportedOpError add
```

`Flatten(1)` 把 `(1, 2, 20)` 變成 `(1, 40)`：shape run 看到的變動維度長度是 40，而 LAYOUT 規則預期輸出長度等於輸入的 20。

### 3.2 `register_pointwise`：自訂 activation

帶一個看似可學參數 `beta` 的 `Swish` 沿時間是 pointwise 的，但作為 leaf 它是未知的：

```python
class Swish(nn.Module):
    def __init__(self, beta=1.5):
        super().__init__(); self.beta = beta
    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)

class Net(nn.Module):                 # Conv1d(2, 4, 5, padding=2) -> Swish -> MaxPool1d(2)
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 5, padding=2); self.act = Swish(); self.pool = nn.MaxPool1d(2)
    def forward(self, x):
        return self.pool(self.act(self.conv(x)))

torch.manual_seed(0)
m = Net().eval(); x = torch.randn(1, 2, 32)
gm = trace_with_leaves(m, Swish)
try:
    streamize(gm, x)
except UnsupportedOpError as e:
    print("before:", type(e).__name__, e)
register_pointwise(Swish)
res = streamize(gm, x)
print("after :", res.analysis.analysis.infos["act"].spec.kind, " min_hop =", res.min_hop)
print("max abs err over hops (2, 6, 32) =", verify_equivalence(gm, res, x, hops=(2, 6, 32)))
```

```
before: UnsupportedOpError node 'act': unknown module type Swish; use register_pointwise() if it is pointwise along time
after : Kind.POINTWISE  min_hop = 2
max abs err over hops (2, 6, 32) = 0.0
```

`register_pointwise(Swish)` 正是 `tests/test_extension_api.py:47-54` 對它的 `Weird` module 做的事；接著 builder 用 `emit_copy`（第 12 章）發出 `act`，把 module 原封不動複製進 streaming graph。

### 3.3 `register_handler`：把因果移動平均當成 WINDOW

一個對最後 `k` 幀取平均的 module（左邊補零、沒有 lookahead）。分成兩半，如第 9 章 §2.11：一個 handler 說它是 `pl = k − 1` 的 `Kind.WINDOW`，一個 recipe 說拿到 buffer 好的 chunk 要怎麼算。這個 module 只暴露自己的 `k` —— 不需要為了借用內建的 `"pool_module"` recipe 而去模仿 `nn.AvgPool1d` 的屬性：

```python
class CausalAvgPool1d(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
    def forward(self, x):
        return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)

def causal_avg_handler(pl_override=None):          # 對時間軸做了什麼
    def h(ctx):
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        k = ctx.module.k
        pl = k - 1 if pl_override is None else pl_override
        #                      t, k, s, d, pl, pr, pad_value, ki, recipe_args
        return window_spec(ctx, t, k, 1, 1, pl, 0, 0.0, 0, {"type": "causal_avg", "k": k})
    return h

def causal_avg_emit(ec: EmitCtx):                  # 拿到 chunk 要怎麼算
    # ec.x 就是 FIFO buffer：pl = k-1 幀的歷史已經接在前面，所以這裡刻意沒有 F.pad
    # —— 那正是串流化取代掉的部分。
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```


先不註冊、再用故意寫錯的 handler（`pl = 0`）、最後用正確的，模型是 `Conv1d(2, 4, 3, padding=1) → CausalAvgPool1d(4) → relu`，`x = randn(1, 2, 32)`：

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 3, padding=1); self.avg = CausalAvgPool1d(4)
    def forward(self, x):
        return torch.relu(self.avg(self.conv(x)))

torch.manual_seed(0)
m = Model().eval(); x = torch.randn(1, 2, 32)
gm = trace_with_leaves(m, CausalAvgPool1d)
try:
    streamize(gm, x)
except UnsupportedOpError as e:
    print("unregistered      :", e)
register_recipe(Kind.WINDOW, "causal_avg", causal_avg_emit)
register_handler(CausalAvgPool1d, causal_avg_handler(pl_override=0))
try:
    streamize(gm, x)
except AxisTrackingError as e:
    print("wrong handler     :", type(e).__name__, e)
register_handler(CausalAvgPool1d, causal_avg_handler())
res = streamize(gm, x); i = res.analysis.analysis.infos["avg"]; s = i.spec
print(f"correct handler   : kind = {s.kind.value}  k = {s.k_eff}  s = {s.s}  pl = {s.pl}  pr = {s.pr}  S = {i.S}  a = {i.a}  b = {i.b}")
print("states            :", [(st.name, st.role, st.init_frames, st.steady_frames) for st in res.state_specs])
print(f"output rf / lookahead: {res.analysis.receptive_field} / {res.analysis.lookahead}  min_hop = {res.min_hop}")
print("max abs err over hops (1, 3, 8, 32) =", verify_equivalence(gm, res, x, hops=(1, 3, 8, 32)))
```

第二次註冊的 handler 會取代第一次的：兩者都是同一型別的 `P_USER` 項目，而同一個 band 內較晚的註冊會贏（第 9 章 §2.10）。

```
unregistered      : node 'avg': unknown module type CausalAvgPool1d; use register_pointwise() if it is pointwise along time
wrong handler     : AxisTrackingError node 'avg': time length 32 -> 32 does not match the window rule (expected 29)
correct handler   : kind = window  k = 4  s = 1  pl = 3  pr = 0  S = 1  a = -4  b = 1
states            : [('s0_conv_fifo', 'fifo', 1, 2), ('s1_avg_fifo', 'fifo', 3, 3)]
output rf / lookahead: 6.0 / 1.0  min_hop = 1
max abs err over hops (1, 3, 8, 32) = 5.960464477539063e-08
```

* 寫錯的 handler 被 `_check`（`axis.py:253-258`）攔下：`pl = 0` 時 WINDOW 規則預測 `(32 − 4)//1 + 1 = 29` 個輸出幀，module 卻產生 32 個。長度探測是你寫 handler 時的安全網。
* `pl = 3` 時：`S = 1`、`a = −1 − 3 = −4`、`b = 1 + (4 − 1 − 3) = 1`（第 10 章的 WINDOW 規則套在 conv 的 `a = −1, b = 1` 上）；`rf = 6`，lookahead 維持 1 —— 因果 op 增加 context，不增加延遲。
* `avg` 的 FIFO 以 `pl = 3` 個零幀初始化（第 6 章），steady state 保留 3 幀 —— 正是 offline module 的 `F.pad(x, (3, 0))`，只是分散到各次呼叫。
* 誤差是 `5.96e-08` 而非 0：`avg_pool1d` 在 chunk 長度 1/3/8/32 上挑到不同 kernel（§1.2 第 1 點）。

`res.forward_gm.code` 顯示標準的 `emit_window` 區塊出現兩次（與 FIFO `cat`、`size`、`pad`、`narrow`，第 12 章），中間包著 recipe 的 `avg_pool1d` 呼叫。如果你的 op 除了緩衝之外不需要額外計算，內建的 `"pad"` recipe（`registry/recipes/builtin.py:83-101`）就是一個可以直接按名稱重用的純 FIFO。

### 3.4 新增一種 `Kind` —— 檢查清單

Handler 只能表達既有的 kind。一種新的時間行為（例如帶 KV cache 的 `ATTN`，或 `LINEAR_UPSAMPLE`）依 pipeline 順序要碰：

1. `temporal.py:16-26` —— 新增 `Kind` 成員；在 `TemporalSpec`（`:29-48`）加上需要的新欄位。
2. `registry/handlers/` —— 回傳該 spec 的 handler，放在所屬 op 家族的模組裡，從該模組的 `install(reg)` 註冊，或用 `register_handler` / `handler_for`。若這個 kind 的 emit 有逐 op 的變化，recipe 放 `registry/recipes/`（見下面第 6 步）。
3. `axis.py:211-223` `_expected_out_len` —— `L → L'` 規則，讓 `_check` 能驗證你的 handler。
4. `analysis.py:109-154` `_pass_rf` —— `S, a, b` 的更新（遞迴類的 kind 用 `a = −inf`）。
5. `analysis.py:190-272` `_pass_counts` —— `N(T)` 與每個攜帶的 state 的 `StateSpec`（role 名稱、初始幀數、用來算 steady / max 大小的 `frames` 陣列）。
6. `builder.py:147-184` `_emit` 分派 + 一個同時處理 forward *與* flush（`self.final`）的 `emit_*` 方法，對你宣告的每個 state 寫 `self.state_out[...]`。
7. `report.py:159-164` `rows` —— 決定新 kind 的 `k / s / pl / pr` 是什麼（目前非 window 的 kind 都是 `None`）。
8. 一個 zoo 模型（`model_zoo/`，第 15 章）搭配寬的 hop 集合；若 `N(T)` 有閉式解就加閉式 vs 模擬的測試；若該 kind 有區間 receptive field，加一個像 `tests/test_receptive_field_reference.py:54` 的 autograd 檢查。

只有第 6 步需要改到 library。如果你的新 emitter 有逐 op 的變化 —— 像 WINDOW、CONVT、UPSAMPLE 那樣 —— 就照 `emit_window_compute` 的做法呼叫 `lookup_recipe(YourKind, spec, n)` 給它一張自己的 recipe 表（第 9 章 §2.11）；之後它的 recipe 就能像所有內建的一樣從外部註冊。

## 4. 練習

**E1.** 為什麼 `x[..., -c:]` 被拒絕而 `x[..., :-c]` 可以串流？`x[..., :-c]` 與 `x[..., c:]` 各建立哪種 state、初始幾幀？

<details><summary>參考解答</summary>

在 `(1, 2, 20)` 上執行：

```python
for label, f in [("x[..., -3:]", lambda x: x[..., -3:]), ("x[..., :-3]", lambda x: x[..., :-3]), ("x[..., 3:]", lambda x: x[..., 3:])]:
    class M(nn.Module):
        def forward(self, x):
            return f(x)
    try:
        r = streamize(M(), torch.randn(1, 2, 20))
        i = r.analysis.analysis.infos["getitem"]
        print(f"{label:12s} OK   kind={i.spec.kind.value} crop={i.spec.crop} S={i.S} a={i.a} b={i.b} states={[(s.role, s.init_frames) for s in r.state_specs]}")
    except UnsupportedOpError as e:
        print(f"{label:12s} UnsupportedOpError: {e}")
```

```
x[..., -3:]  UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., :-3]  OK   kind=crop_tail crop=3 S=1 a=0 b=0 states=[('hold', 0)]
x[..., 3:]   OK   kind=crop_head crop=3 S=1 a=3 b=3 states=[('drop', 3)]
```

`x[..., :-c]` 的意思是「除了最後 `c` 幀的每一幀」：輸出 `j` 就是輸入 `j`，只是 *是否吐出的決定* 延到再收到 `c` 幀之後 —— 這是區域規則（CROP_TAIL 保留最多 `c` 幀的 `hold` buffer，初始 0 幀，永不釋放；flush 時丟掉）。`x[..., c:]` 丟掉最前面 `c` 幀 —— 一個初始為 `c` 的 `drop` 計數器，且 `a = b = c`，因為輸出 0 是輸入 `c`。`x[..., -c:]` 的意思是「整條序列的最後 `c` 幀」：是哪幾幀要到 `flush()` 才知道，且之前的每一幀都得回溯地丟掉 —— 沒有逐幀規則，所以 `registry/handlers/shape.py:94-95` 拒絕它。
</details>

**E2.** `bad_avgpool_count_include_pad`（`AvgPool1d(3, stride=1, padding=1, count_include_pad=False)`）在 `registry/handlers/window.py:109-110` 被拒絕。用支援的 op 改寫它，使其 offline 完全相等 *且* 能串流。

<details><summary>參考解答</summary>

`count_include_pad=False` 是把每個視窗除以裡面 *真實* 幀的數量（兩端 2、中間 3）。視窗和與計數都是普通的補零 average pool：

```python
class AvgNoPadCount(nn.Module):
    def forward(self, x):
        ones = x * 0 + 1                                  # pointwise: 1 wherever a real frame exists
        num = F.avg_pool1d(F.pad(x, (1, 1)), 3, 1) * 3    # windowed sum of x (zeros in the padding)
        cnt = F.avg_pool1d(F.pad(ones, (1, 1)), 3, 1) * 3 # number of real frames in each window
        return num / cnt

e = by_name("bad_avgpool_count_include_pad")
try:
    streamize(e.build(), e.example_input())
except UnsupportedOpError as err:
    print("original:", err)
torch.manual_seed(0)
x = torch.randn(1, 2, 20)
m = AvgNoPadCount()
ref = nn.AvgPool1d(3, stride=1, padding=1, count_include_pad=False)(x)
print("offline equal   :", torch.allclose(m(x), ref, atol=1e-6))
r = streamize(m, x)
print(f"min_hop = {r.min_hop}  rf = {r.analysis.receptive_field}  lookahead = {r.analysis.lookahead}")
print("kinds  :", [(n, i.spec.kind.value) for n, i in r.analysis.analysis.infos.items() if i.S is not None and not i.spec.extra.get("placeholder")])
print("stream max abs err (hops 1, 4, 7) =", verify_equivalence(m, r, x, hops=(1, 4, 7)))
```

```
original: node 'body_0': AvgPool with count_include_pad=False and time padding > 0 is not supported in v1
offline equal   : True
min_hop = 1  rf = 3.0  lookahead = 1.0
kinds  : [('mul', 'pointwise'), ('add', 'pointwise'), ('pad', 'window'), ('avg_pool1d', 'window'), ('mul_1', 'pointwise'), ('pad_1', 'window'), ('avg_pool1d_1', 'window'), ('mul_2', 'pointwise'), ('truediv', 'sync')]
stream max abs err (hops 1, 4, 7) = 0.0
```

`ones` 那條路是 pointwise，所以兩個分支的 `S, a, b` 完全相同，最後的 `truediv` 是不需延遲的 SYNC。串流時左邊界由 `pad` 的 FIFO 處理（初始零 → 幀 0 的計數為 2），右邊界由 `flush()` 處理，它把右 pad 注入兩個分支。這就是 README「Streamizing your own backbone」的「等價改寫」模式。
</details>

**E3.** 預測 `torch.cumsum(x, dim=-1)`、`dim=1` 與 `torch.cumprod(x, dim=-1)` 在 `(1, 2, 20)` 上的行為。沿時間的累加是什麼 `Kind`？呼叫之間帶著什麼？

<details><summary>參考解答</summary>

`cumsum` 有自己的 handler `_cumsum`（`registry/handlers/pointwise.py`），它把 `dim` 和時間軸比較。沿 channel（`dim=1`）時對時間逐點。沿時間時它是累加，所以是*因果*的：幀 `j` 的值是 state 加上 `j` 以前的輸入。它屬於 `Kind.SCAN`：`S' = S`、`a = −inf`、`b' = b`、`N(T) = N_in(T)`，帶一個一幀大的 state，即 accumulator（`role="acc"`，起始為 0）。每次呼叫發射 `cumsum(chunk) + acc`，並把最後一個輸出幀留作新的 accumulator（`Builder.emit_scan`）。`cumprod` 與其他沿時間的 scan 仍被拒絕。

```python
for label, f in [("torch.cumsum(x, dim=-1)", lambda x: torch.cumsum(x, dim=-1)), ("torch.cumsum(x, dim=1)", lambda x: torch.cumsum(x, dim=1)),
                 ("torch.cumprod(x, dim=-1)", lambda x: torch.cumprod(x, dim=-1))]:
    class M(nn.Module):
        def forward(self, x):
            return f(x)
    try:
        r = streamize(M(), torch.randn(1, 2, 20)); print(f"{label:26s} OK, states: {[s.role for s in r.state_specs]}")
    except UnsupportedOpError as e:
        print(f"{label:26s} UnsupportedOpError: {e}")
```

```
torch.cumsum(x, dim=-1)    OK, states: ['acc']
torch.cumsum(x, dim=1)     OK, states: []
torch.cumprod(x, dim=-1)   UnsupportedOpError: node 'cumprod': operates along the time axis (not streamable)
```

因為它就是普通的 `cumsum`，建立在它上面的滑動統計不需要自己的 op：`streamization.CumulativeMean` 是 `cumsum(x) / cumsum(ones_like(x))`，`streamization.CumulativeLayerNorm` 是 Conv-TasNet 的 cLN，即 `GroupNorm(1, C)` 的因果版本（`ops/layers.py`）。*帶衰減*的累加不能這樣組（`decay ** -j` 會溢位），所以是自訂 op `streamization.linear_scan`（`ops/linear_scan.py`），同樣是 `Kind.SCAN`，`ExponentialMovingAverage` 用的就是它；「最近 `W` 幀」的統計則是 `WINDOW`，即 `Tensor.unfold`（`SlidingWindowStat`）。
</details>

## 下一章

[第 19 章 — Lookahead 與 latency：label 平移與 causal model](ch19_lookahead_vs_latency_label_shift_zh.md)：報表的 lookahead 是結構性的；平移訓練 label 會把它變成 latency / accuracy 的旋鈕，而 `d = b` 就是 causal model。接著 [附錄 A](appendix_a_formula_cheatsheet_zh.md) 把全書公式集中在一頁。
