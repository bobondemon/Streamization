# 8. `N(T)`、greedy emission 與 `min_hop`

`[S,a,b]` 描述依賴範圍，但 buffer 規劃還需要離散問題的答案：看過 T 個輸入 frame 後，
每個 node 到底已能吐出幾個 frame？

## `N(T)` 的定義

`N(T)` 是在 greedy FIFO 語意下，網路已收到 `T` 個原始輸入 frame 時，該 node 已確定
可發出的 output frame 數。Placeholder 最簡單：

```text
N_input(T) = T
```

Pointwise/layout 原樣傳播。WINDOW 使用：

```text
N(T) = max(0, floor((pl + N_in(T) - k_fwd) / s) + 1)
k_fwd = max(k_eff, s)
```

`k_fwd` 避免 `kernel < stride` 時，forward call 在尚無足夠資料時過度消耗輸入。
Flush 時 builder 才改用 `k_eff` 並套用 right padding。

對單一路徑，累積結果也可寫成：

```text
N(T) = max(0, floor((T - 1 - b) / S) + 1)
```

這直接顯示 `b` 越大，第一個輸出越晚成熟。

## 為何用模擬而不是只用閉式

DAG 的 SYNC 需要逐 T 比較各分支，ConvTranspose 還有 overlap、drop、hold 等狀態。
因此 analysis 建立 `T=0...T_max` 的整數陣列，按拓撲序傳播 counts，再從陣列直接求
state 的初始化、穩態與最大 frame 數。

`T_max` 至少覆蓋數個 hop 與全圖 RF span，讓 warm-up 狀態進入穩態。RNN 的
`a=-∞` 不會使它無限大；此時以有限的 `b` 估計需要飽和的 lookahead/buffer。

## 分數 frame rate 與 `min_hop`

`S` 是「每個此層 output frame 需要多少網路 input frame」。Upsample 可能令
`S=1/2`，而 stride conv 可能令 `S=2`。希望每次輸入 hop 後，各 node 的期望輸出數
`hop/S` 都是整數。

對所有已約分 `S`，取其**分子**的最小公倍數：

```text
min_hop = lcm(S_0.numerator, S_1.numerator, ...)
```

例如 `S = 1, 2, 2/3, 4/3`，分子為 `1,2,2,4`，所以 `min_hop=4`。

## hop 的選擇

- 未指定 `hop` 時使用 `min_hop`。
- `hop` 是 `min_hop` 的倍數：warm-up 後每次 shape 固定。
- 不是倍數：仍可能正確，但每次呼叫的 frame 數會呈週期變化，因此發出 warning。

`min_hop` 不是模型 latency。Latency 主要由 lookahead、執行 hop 與系統排程共同決定；
較大 hop 通常降低呼叫開銷，卻增加等待一整塊輸入的時間。

