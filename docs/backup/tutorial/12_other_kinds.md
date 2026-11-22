# 12. RNN、ConvTranspose、Upsample 與 Crop

WINDOW 的 FIFO 模型很重要，但不能硬套到所有時間 op。本章整理其他 state machine。

## 單向 RNN

GRU/LSTM 的輸出每一幀依賴所有過去，所以：

```text
S' = S
a' = -∞
b' = b
N'(T) = N_in(T)
```

Builder 將 hidden state 作為額外輸入呼叫原 module，再把新 hidden 寫回 state。空 chunk
時先暫補一幀以避免 PyTorch RNN 拒絕，最後 narrow 回 0，並用 gate 保留舊 hidden。

RNN module 的 `(y, h_n)` 是 tuple；`getitem` handler 將 `y` 標為時間輸出，final
hidden 只允許流向 graph output，不能再作一般中間計算。雙向 RNN 需要未來資料，不支援。

## ConvTranspose：overlap-add

ConvTranspose 每個 input frame 展開成一段 output，相鄰展開段可能重疊：

```text
frame 0: [------]
frame 1:     [------]
                 重疊區相加
```

累積 rate 為 `S'=S/s`。Builder 保存固定長度 `tail` 與新結果相加；另以 `drop` 處理
開頭 padding、`hold` 暫扣尾端。Flush 才依 output padding 與右側裁切規則完成結尾。

Bias 必須在重疊完成後加一次，因此 CONVT recipe 的回傳型別不同於一般 recipe。

## Nearest upsample

整數 factor `f` 使：

```text
S' = S/f
N'(T) = f * N_in(T)
```

Nearest upsample 的每個輸出只複製既有 sample，不需額外跨 chunk state。Builder 仍處理
空輸入暫補，並將 recipe 結果 narrow 到 `n_input*f`。Linear interpolation 需要相鄰
未來點與特殊邊界語意，目前明確拒絕。

## Crop head / tail

同樣是 slicing，串流策略依位置不同：

- `x[..., c:]`：用 `drop` 在最初幾個 chunks 累積丟掉 `c` 個 frame，之後直通。
- `x[..., :-c]`：任何時刻都不能確定目前最後 `c` 個 frame 是否為全序列尾端，因此用
  `hold` 扣住它們；新資料抵達才釋放較舊部分，flush 時捨棄剩餘。

帶 step 的 slicing 不是單純 crop，會改 frame rate/phase，現有 handler 不支援。

## 為何新增 Kind 不是只註冊 recipe

全新 Kind 至少需要：

1. RF 傳播規則。
2. `N(T)` 與 StateSpec 規劃。
3. Builder `_emit` 分支。
4. Handler/spec constructor；必要時才再加 recipe。

Recipe registry 是替換「核心 op 如何發射」的擴充點，不是完整 state-machine plugin。

