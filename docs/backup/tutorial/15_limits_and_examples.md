# 15. 限制、錯誤與完整案例

Streamization 保證的是「在已建模的時間語意內精確重現離線圖」，不是所有 shape 可跑的
PyTorch op 都能自動串流。

## 三種主要錯誤

### UnsupportedOpError

Op 的語意不在支援範圍，例如：

- attention、沿時間的 reduction/softmax/normalization。
- bidirectional RNN。
- 非 nearest interpolation、pooling `ceil_mode=True`。
- 未註冊的 function/module/method。
- final RNN state 被拿去做中間計算。

這類問題需改模型、加入正確擴充，或實作新的 state machine。

### AxisTrackingError

Shape probing 無法唯一追蹤時間，或 handler 規格與真實長度不符。例如 flatten 合併
time/channel、rank 隨長度改變、自訂 handler 填錯 padding。

### AlignmentError

多時間輸入的 effective stride `S` 不同，無法逐索引直接融合。這與可由 delay line
修正的同 rate 路徑延遲不同。

## 目前的重要假設

- 第一個 example argument 是主要、單一帶時間的 tensor。
- 主要用途是 inference；training mode 下具有跨時間統計的行為不等價。
- Right padding 必須由 flush 圖在各層處理。
- Fractional-rate RF 可能是安全上界。
- Runtime 使用 eager 的動態長度 graph；固定 shape、compile 等需另外評估。PT2E 量化（`torch.export` → `convert_pt2e`）的 graph 可直接串流化，見 [`docs/pt2e.md`](../pt2e.md)。

## 完整 CRNN 案例

[`examples/crnn.py`](../../examples/crnn.py) 同時包含：

1. stride convolution：改變 `S`。
2. residual add：identity branch 需要 sync delay。
3. max pool：再增加累積 stride。
4. transpose：移動 time dimension。
5. GRU：攜帶 hidden state、RF 左界為 `-∞`。
6. Linear：在最後維逐 frame 運算。

從 repo 根目錄執行：

```bash
python examples/crnn.py
```

範例會印出分析表、所有 state specs、產生的 forward graph，並以多種 hop 比對 streamed
與 offline 結果。閱讀輸出時可依序問：

- 最終 `S_out` 與 `min_hop` 是否符合兩次下採樣？
- residual 的哪個分支有 sync state？
- 各 WINDOW FIFO 的 `init_frames` 是否等於 left padding？
- GRU 的 hidden state 為何沒有 `"T"` dimension？
- flush 輸出了多少 warm-up 時尚未成熟的 frame？

## 模型開發時的建議流程

1. 先以代表性長度與 batch 建立 `GraphModule`。
2. 執行 `streamize()`，先處理明確錯誤，不要把未知 op 隨意標 pointwise。
3. 閱讀 Report 的 `S/a/b`、branch alignment 與 buffer 峰值。
4. 用 hop=1、min_hop 倍數、整段輸入及隨機切塊驗證。
5. 再以實際部署 dtype、batch、device 測量效能與記憶體。

## 進階閱讀與測試

- [`examples/rf_backbones.py`](../../examples/rf_backbones.py)：大型 CNN 的 RF 參考驗證。
- [`examples/demucs_dns48.py`](../../examples/demucs_dns48.py)：真實語音模型、週期長度與報告。
- [`tests/test_model_zoo.py`](../../tests/test_model_zoo.py)：大量支援／預期拒絕模型。
- [`tests/test_fuzz.py`](../../tests/test_fuzz.py)：隨機 DAG 與 chunking。
- [`tests/test_convtranspose.py`](../../tests/test_convtranspose.py)：ConvTranspose 參數網格。

完成本教學後，遇到新 op 時應先問：「它如何改變時間座標？」、「什麼時候一個輸出才
成熟？」、「跨 chunk 必須留下什麼？」。Handler、analysis、builder 與 recipe 正是把
這三個問題分層實作。

