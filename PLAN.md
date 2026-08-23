# Streamization：offline fx.GraphModule → streaming fx.GraphModule

## 背景 (Context)

全新專案（目錄目前是空的）。目標是做一個 Python package：輸入一個 **offline** 的序列模型
`torch.fx.GraphModule`，沿著指定的時間軸，依 distill.pub《Computing Receptive Fields》的公式
（推廣到任意 DAG，以 topological order 走一遍）分析每個 node，然後輸出：

1. 一個 **streaming** `GraphModule`，functional 介面 `forward(x_chunk, *states) -> (y_chunk, *new_states)`，
   外加一個 `flush` `GraphModule` 處理串流結尾（每層各自注入自己的 right padding）。
2. 一份 **分析報告**：每個 node 的 receptive field `[a, b]`、累積 stride / frame rate、左右 padding、
   lookahead 與 delay、**keeping buffer**（state 記憶體，steady state 與 warm-up 最大值）、
   **working buffer**（topological order 上 live tensor 的峰值 bytes）、以及 **最小 input hop** `H`（每次呼叫的 frame 數）。

使用者已定案的決策：
- **Exact FIFO 語意**：每個 temporal node 保留一個 input FIFO；初始 state = 該層 left padding 的值；
  warm-up 的前幾次呼叫可能吐出較少（或 0）個 frame；`concat(串流輸出) + flush` 與 offline 結果 allclose。
- **Functional** 介面 + `init_state()` + `StreamRunner` wrapper。
- 提供 **flush**。
- **v1 支援的 op**：pointwise、Conv1d/2d、Max/AvgPool1d/2d、Linear、activation、layout ops、多輸入 op
  （add/mul/cat/…）的分支對齊、**RNN/GRU/LSTM**、**ConvTranspose1d/2d**、**Upsample (nearest)**。
  Attention / 沿時間軸的 reduction / bidirectional RNN / linear interpolation → 丟 `UnsupportedOpError` 並指名 node。
- 建立 **`model_zoo/`**：收錄多種不同類型的模型，每個模型都必須通過串流化等價性驗證（作為測試的固定資料集）。

環境：Python 3.10.9 + torch 2.13.0（`/Users/cschen/miniconda3/bin/python`）、numpy 2.2.6、已有 `uv`；
pytest 尚未安裝（用 `uv pip install --python /Users/cschen/miniconda3/bin/python pytest` 安裝）。

已在此 torch 版本驗證過、直接影響設計的事實：
- `conv_transpose(p, op)` == `cat(full_nobias, zeros(op))[p : F-p+op] + bias`（含 p>k−s、k<s、dilation 的情況）。
- `F.conv1d` / pooling / `F.interpolate` / GRU 遇到比 kernel 短或長度 0 的輸入會 **raise** → builder 必須 pad 再 narrow，不能用分支。
- MaxPool 的 padding 值是 **-inf** 而非 0。
- fx codegen 可以直接處理純 int 運算 node（`operator.sub/floordiv`、內建 `max/min`、`x.size(d)`、`new_zeros((.., size_node))`）；
  `cat([empty, x])`、`narrow(…, 0)` 皆可正常運作。

## 套件結構

```
Streamization/
  pyproject.toml, README.md        # uv 專案、綁定 conda 直譯器；deps torch, numpy；dev pytest
  streamization/
    __init__.py     # streamize(gm, example_input, time_dim=-1, hop=None) -> StreamizeResult；re-exports
    errors.py       # UnsupportedOpError(node, reason), AxisTrackingError, AlignmentError
    temporal.py     # Kind enum, TemporalSpec, StateSpec, NodeInfo, StreamizeResult dataclasses
    axis.py         # 時間軸 / batch 軸追蹤（ShapeProp 跑兩種長度做一致性檢查）
    registry.py     # (node.op, target / module type) -> spec 萃取器；pointwise 與禁止 op 表；register_pointwise()
    analysis.py     # 每個 node 的 S/a/b/rf/lookahead、最小 hop H、frame 數模擬 N_n(T)、sync 判定、state 大小
    builder.py      # _build(final: bool) -> fx.Graph；各 Kind 的組圖配方；共享參數的薄 wrapper module
    runner.py       # init_state, StreamRunner(feed/flush/run), verify_equivalence
    report.py       # Report dataclass、to_dict()/to_table()；用 fx.Interpreter 量測 working buffer
  model_zoo/
    __init__.py     # ZOO: list[ZooEntry]；ZooEntry(name, build() -> nn.Module, example_input, time_dim, tags, expect_error)
    conv.py         # causal TCN（dilated）、non-causal conv stack、stride/dilation 混合、k<s、Conv2d 時間軸在 H 或 W
    pool.py         # MaxPool/AvgPool（padding>0、stride≠kernel）、conv+pool 下採樣 stack
    residual.py     # residual block（分支 lookahead 不同）、三路 add、channel cat（DenseNet 式）、broadcast 常數相乘
    rnn.py          # RNN/GRU/LSTM × batch_first × num_layers、回傳 h_n 的模型、conv→GRU→Linear 的 CRNN
    upsample.py     # ConvTranspose1d/2d（p/op/d/groups 組合）、Upsample nearest ×2/×3、U-Net（conv s=2 ×2 → convT ×2 + skip）
    layout.py       # permute/transpose/view/reshape(-1)/unsqueeze/squeeze/getitem、Linear 作用在 channel 軸、causal pad 後 crop
    speech.py       # 較真實的組合：Conv2d 頻譜前端 → reshape → GRU → Linear；TCN 分離器；encoder–decoder
    unsupported.py  # 預期報錯的模型：softmax/mean over time、bidirectional、ceil_mode、count_include_pad=False、linear interp、attention
  tests/
    conftest.py     # model_zoo fixtures、run_offline/run_streamed/assert_equiv 等 helper
    test_registry.py test_axis.py test_analysis.py test_window.py test_sync.py
    test_rnn.py test_convtranspose.py test_upsample.py test_report.py
    test_model_zoo.py   # parametrize over ZOO × hops × flush 情況：每個 zoo 模型都要過
    test_fuzz.py
  examples/crnn.py  # 端到端示範：trace → 印報表 → 逐 chunk 串流
```

## 核心資料結構（`temporal.py`）

- `Kind`：`POINTWISE, LAYOUT, WINDOW, SYNC, RNN, CONVT, UPSAMPLE, CROP_HEAD, CROP_TAIL, CONST`
- `TemporalSpec`：`kind, time_dim, k_eff (=d(k-1)+1), s, pl, pr, pad_value (0 / -inf), f (upsample 倍率), p, op (convT),
  crop, kernel_index ((kH,kW) 中哪個是時間), batch_first, compute（在 stream graph 中如何以時間 padding=0 呼叫該 op）`
- `StateSpec`：`name ("s{idx}_{node}_{role}"), owner, role ('fifo'|'sync'|'tail'|'drop'|'hold'|'h'|'c'), time_dim,
  shape（含 'B'/'T' 符號）, dtype, init_frames, init_value, steady_frames, max_frames, bytes_steady, bytes_max`
- `NodeInfo`：`name, op, time_dim, shape, spec, S（Fraction：每個輸出 frame 對應幾個網路輸入 frame）, rate=1/S,
  a, b（RF 偏移量，以網路輸入 frame 計；RNN 的 a=-inf）, rf=b-a+1, lookahead=max(b,0), counts N(T),
  hop H 下每次呼叫的 in/out frame 數, needs_sync, sync_surplus, states, out_bytes, live_bytes`
- `StreamizeResult`：`forward_gm, flush_gm, state_specs, hop, min_hop, analysis, init_state(batch_size, device, dtype), runner()`

## 數學（analysis.py / axis.py）

**時間軸追蹤**：placeholder 的 time = 正規化後的 `time_dim`。unary pointwise 直接沿用；binary broadcasting 要求所有帶時間軸的輸入
其「右對齊」的時間位置相同，不帶時間軸的輸入在該位置必須是 size 1 或不存在。transpose/permute/unsqueeze/squeeze 重新對應
（squeeze 掉時間軸 → 報錯）；flatten/view/reshape：由 in/out shape 推算位置，ShapeProp 以兩種序列長度（L、L+7）各跑一次且推論結果必須一致
（可偵測時間軸被合併）；view/reshape 引數中的時間長度字面值在 stream graph 裡改寫成 `-1`。getitem：對時間軸取 int / 有 step / 部分 slice → 報錯，
但 `x[..., c:]` → `CROP_HEAD(c)`、`x[..., :-c]` → `CROP_TAIL(c)`。Linear 在 time ≠ 最後一維時視為 pointwise；matmul 只允許 time 當 batch 維；
沿時間軸的 reduction/softmax/LayerNorm → 報錯；BatchNorm 必須是 eval；沿時間軸 cat → 報錯。
Conv1d/Pool1d/ConvT1d 要求 time = 最後一維；2d 版本 time ∈ {H, W} → `kernel_index`。

**Frame rate**：`S`：placeholder 1；WINDOW `S·s`；CONVT `S/s`；UPSAMPLE `S/f`；SYNC 要求所有輸入的 `S` 相同（否則 `AlignmentError`）。
**最小 hop** `H = lcm_n numerator(S_n)`。任何 hop 都接受（FIFO 語意與切塊方式無關）；非 `H` 倍數只是每次呼叫的 shape 不固定（發出 warning）。
例：conv(s=2) → convT(s=3) → conv(s=2)：S = 1, 2, 2/3, 4/3 → H = 4；每次呼叫 4 → 2 → 6 → 3 frames。

**RF 偏移量**（輸出 frame j 的錨點 = 網路輸入位置 `j·S`）：WINDOW `a' = a - pl·S, b' = b + (k_eff-1-pl)·S`；
CONVT `a' = a + (p-k_eff+1)/s·S, b' = b + (p/s)·S`；CROP_HEAD `+cS`；RNN `a=-inf`；SYNC `a=min, b=max`。
總 RF `b_out - a_out + 1`；lookahead `max(b_out, 0)`；第一個輸出出現在收到 `floor(b_out)+1` 個輸入 frame 之後。

**Frame 數與分支對齊**：`N_n(T)` = 網路看過 `T` 個輸入 frame 後，node n 已吐出的 frame 數；每個配方都是 greedy，所以與切塊方式無關。
以整數模擬 `T = 0..T_max (= 4H + 2·ceil(rf) + 64)`：
WINDOW `N = max(0, (pl + N_in - k_fwd)//s + 1)`，其中 **`k_fwd = max(k_eff, s)`**（避免 k<s 時過度消耗；flush 用真正的 `k_eff`），
state frame 數 `= pl + N_in - s·N`；SYNC `N = min_i N_i`，surplus_i `= N_i - N`；CROP_HEAD `max(0, N_in - c)`；UPSAMPLE `f·N_in`；CONVT 見下。
只有在某些 `T` 下各輸入的 `N_i(T)` 不同時才真的插入 SYNC node。
Residual 例子（A = conv k=3,pl=1,pr=1；B = identity；add）：`N_A = max(0,T-1)`、`N_B = T` → B 得到一個 1-frame 的 sync FIFO（即「delay line」），
warm-up 與 steady state 都精確；flush 時釋放。

**ConvTranspose**（`τ = max(k_eff-s, 0)`、`D = p + max(0, s-k_eff)`、`h = max(0, D-τ-op)`；state：`tail`(τ, 零)、`drop`(dummy, p frames → 0)、`hold`(≤ h)）：
每個 n-frame chunk：`full = convT_nobias(pad_to_≥1(x))` narrow 到 `(n-1)s+k_eff`；overlap-add 到 `cat(tail, zeros(n·s))`；吐出前 `n·s`、保留最後 `τ`；
丟掉 `min(len(drop), ·)` 個開頭 frame；扣留 `h` 個 frame；**bias 在吐出時才加**。Flush：在累積的 tail 後接 `op` 個零，全部釋放，最後右側丟 `D`。
總長 `= (L-1)s + k_eff - 2p + op = L_out` ✓（p>τ 與 k<s 皆已驗證）。

**Upsample**：只支援 nearest/nearest-exact、時間軸整數 `scale_factor`；無 state：`narrow(upsample(pad_to_≥1(x)), 0, n·f)`。

**RNN**：`x1 = pad_right(x, max(0,1-n))`；`out, h1 = rnn(x1, h)`；`y = narrow(out, t, 0, n)`；`h' = h + (h1-h)·(n>0)`（LSTM 的 h、c 皆如此）。
原圖的 `getitem 0/1` 消費者原樣複製。初始 shape 取自 `tensor_meta[1]`。報錯：bidirectional、非常數的外部 `h0`。

**Pooling**：MaxPool `pad_value=-inf`，`ceil_mode=True` → 報錯；AvgPool `count_include_pad=False` 且時間軸有 padding → 報錯。

**Buffer**：keeping = Σ 所有 state（frames × frame_numel × itemsize），分別報 steady state 與 warm-up 最大值。
working = 在 hop H warm-up 後，用 `fx.Interpreter` 子類跑一次，記錄每個輸出的 `untyped_storage().data_ptr()`/nbytes，算出每個 node 的最後使用點，
取執行步驟中 live storage bytes 的峰值（以 storage 去重，view 不算額外記憶體）。

## Builder 配方（`builder.py`）

`_build(final: bool)` 以 topological order 走原圖並維護 `env` 對應。Placeholder：`x`，接著每個 `StateSpec` 一個（topological 順序）。
Root = dict `{target: obj}`，兩個 GraphModule **共享**：原 module/參數以 reference 放入，薄 wrapper `"{target}_stream"` 以時間 padding=0
呼叫 `F.convNd`/`F.*_pool`（不 deepcopy，保留 parametrization / weight_norm）。最後 `GraphModule(root, graph)`、`graph.lint()`、`recompile()`。

- POINTWISE/LAYOUT/CONST：`graph.node_copy`；改寫 view/reshape 的時間項；去 in-place（`relu_`→`relu`、`inplace=True`）。
- WINDOW：`buf = cat([state, x] + [full(pr, v)] if final)`；`L = buf.size(t)`；
  `n_out = max(0, (L - (k_eff if final else k_fwd))//s + 1)`；`pb = cat(buf, full(max(0, k_eff-L), v))`；
  `y = narrow(compute(pb), t, 0, n_out)`；`state' = narrow(buf, t, n_out·s, L - n_out·s)`。初始 state `full(pl, v)`。
- SYNC：每個帶時間軸的輸入 `buf_i = cat(state_i, x_i)`；`m = min(sizes)`；op 作用在 `narrow(buf_i, 0, m)`；剩餘 → states。
- RNN / CONVT / UPSAMPLE / CROP_HEAD（drop FIFO）/ CROP_TAIL（hold FIFO，`m = max(0, L-c)`）：如數學一節。
- Output：`(與原圖輸出結構相同的 y, *new_states)`。Flush 簽名 `flush_gm(x_last, *states)`（`x_last` 可以是空 chunk 或最後一個不足量的 chunk）；回傳的 states 是殘餘值。

## API（`__init__.py`, `runner.py`）

`streamize(gm, example_input, time_dim=-1, hop=None, batch_dim=0) -> StreamizeResult`。
`StreamRunner(result, batch_size, device, dtype)`：`feed(chunk) -> y`、`flush(last=None) -> y_tail`、`run(x, hop)`。
`verify_equivalence(gm, result, x, hops) -> max_abs_err`。`Report.to_table()` 逐 node 印出
`k_eff s pl pr S rate a b rf lookahead in/out-per-call state_frames keeping_bytes live_bytes`。

## model_zoo 設計

- `ZooEntry(name, build: Callable[[], nn.Module], example_input: Callable[[], Tensor], time_dim: int, tags: set[str], expect_error: type|None)`。
  `build()` 固定 seed，回傳 `eval()` 後的 module；`example_input()` 回傳長度足以涵蓋 RF 的隨機輸入。
- `ZOO` 依檔案分類（conv / pool / residual / rnn / upsample / layout / speech / unsupported），每類至少 4–6 個模型，合計 30+ 個。
- `test_model_zoo.py` 對每個 `expect_error is None` 的模型：`symbolic_trace` → `streamize` → 以 hops `{1, H, 2H, 隨機, 非 H 倍數}`、
  結尾為空 chunk 與不足量 chunk 兩種情況，驗證 `allclose` 與長度完全相同；`expect_error` 的模型驗證會丟出指定例外並在訊息中指名 node。
- 每個 zoo 模型另外跑屬性測試：經驗 RF（擾動單一輸入 frame 觀察哪些輸出 frame 改變）必須等於報表的 `[a, b]`；
  在 hop H 下 warm-up 後每次呼叫 shape 固定；報表的 keeping buffer bytes 等於實際 state 大小。
- 模型逐步加入：對應實作步驟 5–8 各自加入該類模型，步驟 10 補上 `speech.py` 組合模型；**全部模型都要通過才算完成**。

## 實作步驟（每步可獨立測試）

1. 鷹架：`pyproject.toml`（uv、conda 直譯器）、`errors.py`、`temporal.py`、安裝 pytest；smoke test。
2. `registry.py` 萃取器（Conv/Pool/pad/ConvT/Upsample/RNN/crop）+ pointwise/禁止表、引數正規化
   （含 `padding='same'` 拆分 `pl = total//2, pr = total-pl`）。測試：spec 欄位、禁止 op 報錯含 node 名。
3. `axis.py`（ShapeProp 雙長度）。測試：permute/view/unsqueeze/getitem 鏈、Conv2d 時間在 H 或 W、Linear 作用在 channel、flatten 合併時間軸的偵測。
4. `analysis.py`：S/a/b/rf/lookahead、H、frame 數模擬、sync 判定、state 大小。測試：閉式解 vs 模擬；經驗 RF == `[a, b]`。
5. `builder.py` WINDOW + pointwise + 輸出、`runner.py`、兩個 graph；加入 `model_zoo/conv.py`、`pool.py`。
   測試：conv stack（causal/non-causal、s>1、dilation、k<s、Conv2d 兩種軸、MaxPool -inf、AvgPool）× hops → allclose + 長度。
6. SYNC + CROP/PAD；加入 `model_zoo/residual.py`、`layout.py`。測試：lookahead 不同的 residual、三路 add、channel cat、stride 不一致報錯。
7. RNN；加入 `model_zoo/rnn.py`。測試：RNN/GRU/LSTM × batch_first × num_layers、回傳 `h_n`、空 chunk warm-up（hop 1 → conv k=5 → GRU）。
8. CONVT + UPSAMPLE；加入 `model_zoo/upsample.py`。測試：(k,s,p,op,d,groups) 網格含 p>τ、k<s；2d；U-Net；nearest ×2/×3；linear → 報錯。
9. `report.py`：keeping/working buffer、表格。測試：報表 steady bytes == warm-up 後實測 state bytes；峰值 ≥ 最大單一中間張量。
10. `model_zoo/speech.py`、`unsupported.py` 補齊；`test_model_zoo.py` 全數通過；fuzz test（隨機 op 鏈 / DAG、隨機 hop）；README 與 `examples/crnn.py`。

## 驗證方式

- `pytest tests/`：測試矩陣 + model_zoo 中每個模型：`torch.allclose(offline(x), concat(feed…)+flush, rtol=1e-5, atol=1e-6)`
  且輸出長度完全相同，涵蓋 hops `{1, H, kH, 隨機, 非 H 倍數}` 與結尾空 / 不足量 chunk。
- 屬性測試：經驗 RF 等於報表 `[a, b]`；最小 hop 下 warm-up 後 shape 固定；keeping buffer bytes 與實際 state 相符。
- 端到端示範 `examples/crnn.py`：trace conv-pool-GRU-linear 模型、印報表、逐 chunk 串流。

## 風險 / 預設

- 「bit-exact」實際以 allclose 判定（不同 chunk 長度可能走不同 GEMM kernel）；README 說明。
- warm-up 期間 shape 會變 → v1 是 eager；hop H 的 steady state shape 固定（之後可考慮 torch.compile）。
- 未知 op 預設報錯；提供 `register_pointwise(target)` 作為逃生口。
- `padding_mode != 'zeros'`、reflect/replicate pad、linear interpolation、`ceil_mode`、bidirectional → v1 報錯。
- v1 只支援單一帶時間軸的 tensor 輸入；`init_state` 的 batch size 預設用範例輸入的 batch。
- 使用者看完 plan 確認可行後，先將此 plan 存到專案根目錄（例如 `PLAN.md`），再開始執行。
