# 9. StateSpec 與 buffers

Counts pass 不只算輸出數，也把「尚未消耗／尚不能發出」的內容轉成 `StateSpec`。

## WINDOW FIFO

對 WINDOW：

```text
fifo_frames(T) = pl + N_in(T) - s * N_out(T)
```

初始 FIFO 有 `pl` 個 padding frame；一般 conv/avg pool 值為 0，max pool 為 `-∞`。
每次 builder 串接 `state + chunk`，計算成熟視窗後，以 `n_out*s` 為消耗量保留尾端。

```text
舊 FIFO        新 chunk
[ history ] ++ [ new frames ]
      | 完整視窗 -> outputs |
                           [剩餘] -> 新 FIFO
```

## SYNC delay line

SYNC state 保存較快分支的 `N_i(T)-min N(T)` 個 frame。它沒有初始 padding；只有某分支
真的領先時才建立，完全同步的多輸入 op 不增加 state。

## ConvTranspose：tail、drop、hold

Transposed convolution 不是一般 FIFO：

- `tail`：相鄰 chunk 產生的輸出會重疊，保存尚待 overlap-add 的尾端。
- `drop`：只在序列開頭丟棄 padding 對應的 frame，以整數長度 state 表示剩餘量。
- `hold`：暫扣末端，直到能判斷它不是離線定義應裁掉的尾部。

Bias 必須在 overlap-add 後才加入，否則重疊區會重複加 bias。

## Crop 與 RNN

- `CROP_HEAD` 使用 `drop` 記錄還要丟幾個開頭 frame。
- `CROP_TAIL` 使用 `hold` 永遠扣住最後 `crop` 個 frame；flush 時捨棄。
- RNN 的 `h` / `c` 是固定 shape hidden state，沒有 `"T"` dimension。常數 `h0`
  會複製進 `init_tensor`，否則依 shape 建立初值。

## StateSpec 的大小欄位

- `init_frames`：runner 初始化時 state 的時間長度。
- `steady_frames`：模擬到穩態 `T_max` 的長度。
- `max_frames`：warm-up 到穩態之間觀察到的最大長度。
- `frame_numel`：一個時間 frame 的元素數，用來估 bytes。

Batch/time dimension 以 `"B"`、`"T"` 保存在符號 shape，讓 runtime 可換 batch size。

## Keeping buffer 與 working buffer

兩者不要混為一談：

- **keeping buffer**：跨呼叫保存的 states，來自所有 `StateSpec.bytes_*` 加總。
- **working buffer**：單次 forward graph 內同時存活的 tensor storage 峰值，由
  `Report.measure_working_buffer()` 實際執行並做 liveness 估計。

前者是串流化新增的持久狀態；後者也包含當次中間 activation。Report 同時呈現兩項，
才能較完整評估記憶體需求。

