# 6. Receptive field：`S`、`a`、`b`

只知道某層 kernel size 不足以回答串流問題；我們要知道每個 output frame 最早依賴哪個
網路輸入、最晚又依賴哪個網路輸入。

## 統一座標

對任一 node 的 output frame `j`，Streamization 用三元組 `[S,a,b]` 表示其輸入依賴：

```text
output[j] 依賴網路輸入區間 [j*S + a, j*S + b]
```

- `S`：相鄰 output frame 的錨點在網路輸入座標相隔多少 frame。
- `a`：依賴區間相對錨點的左界。
- `b`：依賴區間相對錨點的右界。
- receptive field size：`b - a + 1`。
- lookahead：`max(b, 0)`。

Placeholder 從 `[1,0,0]` 開始。對 pointwise/layout op，三者原樣傳遞。

下圖以 `[S,a,b]=[2,-1,3]` 為例。紅點是 `j*S` 的錨點；每往下一個 output frame，
錨點向右移 `S=2`，而依賴區間永遠由錨點向左 `1`、向右 `3`：

![S、a、b receptive field 座標：輸出錨點、輸入依賴區間與 lookahead](assets/receptive_field_sab.svg)

## WINDOW 的傳播公式

若上游為 `[S,a,b]`，目前視窗參數為 effective kernel `k`、stride `s`、left padding
`pl`，則：

```text
S' = S * s
a' = a - pl * S
b' = b + (k - 1 - pl) * S
```

例：`Conv1d(k=3, s=1, padding=1)`：

```text
[1,0,0] -> [1,-1,1]
```

output 0 依賴輸入 `[-1,1]`，負索引部分由 left padding 提供；`b=1` 表示需看見一個
未來 frame 才能確定輸出。

再接一層 `k=3, s=2, padding=0`：

```text
[1,-1,1] -> [2,-1,3]
```

此時 RF 為 5，output frame 間隔為 2 個原始輸入 frame，lookahead 為 3。

## 與 Distill receptive field 記號的關係

Report 中：

- `effective_stride = S`
- `effective_padding = -a`
- `receptive_field = b-a+1`

原始 receptive-field 文獻多關注單路 CNN 的輸入覆蓋範圍；本專案把同一座標擴展到
DAG、分數 frame rate、RNN，並把 `b` 直接連到串流等待未來資料的需求。

## RNN 與分數邊界

單向 RNN 的 output 依賴全部歷史，因此 `a=-∞`，但 `b` 仍保持有限；這讓 RF 是無限，
同時 warm-up/lookahead 計算仍能終止。

ConvTranspose 與 upsample 可能產生分數 `S,a,b`。程式使用 `Fraction` 保持精確算術；
在這類路徑上，區間有時是實際依賴的安全上界，而非每一端都緊貼。

## 如何驗證

[`tests/test_receptive_field_reference.py`](../../tests/test_receptive_field_reference.py)
將 `(rf, S, -a)` 對照公開 receptive-field 參考資料；
[`tests/test_analysis.py`](../../tests/test_analysis.py) 也以 autograd 實際探測輸入依賴。

單路徑公式只是開始。分支合併時，除了依賴區間，還要處理 frame rate 與成熟時間。

