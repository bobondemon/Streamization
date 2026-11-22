# 7. 多路徑與對齊

考慮 residual：

```python
y = conv(x) + x
```

兩個 tensor shape 可能相同，卻不代表它們在串流時間上已對齊。Streamization 分別處理
「frame rate 不同」與「相同 rate、成熟進度不同」。

## 第一種：不同 `S`，不能直接融合

若一支經 stride 2 convolution，另一支仍為 `S=1`，兩邊 frame index 代表不同輸入
時間。`_pass_rf()` 在 `Kind.SYNC` 強制所有輸入的 `S` 相同，否則拋出
`AlignmentError`。截斷 tensor 使 shape 碰巧相同並不能修正時間語意。

## 第二種：相同 `S`，但依賴未來的程度不同

假設：

```text
conv branch:     [S=1, a=-1, b=1]
identity branch: [S=1, a= 0, b=0]
```

要計算同一索引的 add，必須等 conv branch 看見下一個 frame。Identity branch 會先產生
資料，因此需要 delay line 暫存。

RF pass 對 SYNC 取聯集：

```text
S = 共同的 S
a = min(a_i)
b = max(b_i)
```

這表示合併後依賴所有分支的總區間。真正的 delay 大小則由 counts pass 計算。

## 以 `N(T)` 對齊成熟進度

令每支 `N_i(T)` 表示看過 T 個網路輸入 frame 時已成熟的輸出數。SYNC 只能發出所有
分支都具備的部分：

```text
N_sync(T) = min_i N_i(T)
surplus_i(T) = N_i(T) - N_sync(T)
```

只要某支 surplus 曾大於 0，analysis 就為它建立 `role="sync"` 的 StateSpec。Builder
每次把「舊 delay line + 新輸入」串接，各支取共同最短長度做原始 add/cat，剩餘內容
寫回 state。

![Residual 多路徑對齊：較快 identity 分支的 surplus 寫入 sync delay line](assets/multipath_delay.svg)

圖中 identity 已成熟 `i0,i1,i2`，conv 只成熟 `c0,c1`；本次只能發出兩組共同前綴，
`i2` 不是丟棄，而是進入 delay line，等下次 conv 的對應 frame 成熟。

若所有 surplus 永遠是 0，`needs_sync=False`，builder 直接複製原始 op，不增加 state。

## RF center 與報告

Report 以 `(a+b)/2` 顯示各分支 RF center。Center 不同會標為 `MISALIGNED`，意思是
原始模型各分支取樣中心不同；Streamization 仍可用 delay line 保持**原始離線模型**
的語意。這不是擅自重設模型權重或改變 center。

## 一個重要區分

- `AlignmentError`：不同 `S`，目前無法定義逐 frame 的直接融合。
- `MISALIGNED centres`：`S` 相同但路徑延遲不同，可由 delay line 精確重現。

[`tests/test_sync.py`](../../tests/test_sync.py) 涵蓋 residual、三路 add、cat 與不需要
state 的完全對齊情形。

