# 4. Kind 與三種規格物件

Streamization 不讓 builder 逐一辨識 `Conv1d`、`avg_pool1d`、`F.pad`。Handler 先把
眾多 FX op 正規化成少數時間語意 `Kind`，後續分析與建圖只需處理這些語意。

## Kind

- `POINTWISE`：每個 output frame 只依賴同索引 input frame。
- `LAYOUT`：數值上 pointwise，但 time dimension 移動。
- `WINDOW`：conv、pool、pad 等滑動視窗。
- `SYNC`：多個帶時間輸入的 elementwise op，需要同步分支進度。
- `RNN`：攜帶 hidden state。
- `CONVT`：transposed convolution，以 overlap-add 串流化。
- `UPSAMPLE`：整數倍 nearest upsample。
- `CROP_HEAD` / `CROP_TAIL`：從序列頭／尾裁切。
- `CONST`：不帶時間軸。

## TemporalSpec：單一 op 的時間語意

`TemporalSpec` 是 handler 的輸出。對 WINDOW 而言，重要欄位為：

```text
k_eff = dilation * (kernel - 1) + 1
s     = time stride
pl/pr = 左／右 padding
time_dim / out_time_dim
recipe_args = 建圖時選 recipe 的標籤與參數
```

它描述「這個 op 如何改變時間」，不是累積到全模型的結果，也不是 runtime tensor。
`extra` 保存少數特殊協定，例如 placeholder、RNN tuple output、shape runs。

## NodeInfo：原始 FX node 的累積分析紀錄

`classify_graph()` 為每個 node 建一個 `NodeInfo`，放入 shape、dtype、axis 與 spec。
`analyze()` 之後再原地補上：

- `S, a, b`：相對於網路輸入的累積時間座標。
- `counts`：`N(T)`。
- `needs_sync` / `sync_surplus`。
- 此 node 擁有的 `states`。
- 每次呼叫的 frame 數與報告用記憶體資料。

所以 `TemporalSpec.s=2` 是「此 op 的 stride」，`NodeInfo.S=4` 則可能是前面多層累積後
「每個此 node output frame 對應 4 個網路 input frames」。

## StateSpec：跨呼叫攜帶的 tensor 契約

`StateSpec` 描述 state 的名稱、owner、role、dtype、符號 shape 與初始化／穩態／最大
frame 數。`"B"` 與 `"T"` 在初始化時才具體化。例如：

```text
shape = ("B", 8, "T")
role = fifo
init_frames = 2
steady_frames = 3
```

它是 builder 與 runner 的介面：builder 依固定順序建立 state placeholders/returns，
`StreamizeResult.init_state()` 依相同順序建立初值。

## 三者的生命週期

```mermaid
sequenceDiagram
  participant H as Handler
  participant C as classify_graph
  participant A as analyze
  participant B as Builder
  participant R as Runner
  H->>C: TemporalSpec
  C->>A: NodeInfo(spec, shape, axis)
  A->>A: 填 S/a/b/counts
  A->>B: NodeInfo + StateSpec list
  B->>R: forward_gm / flush_gm
  R->>R: concrete state tensors
```

不要把 `StateSpec` 當 state tensor：前者是靜態規格，後者才是每個 stream instance
各自持有、會隨 `feed()` 更新的資料。

