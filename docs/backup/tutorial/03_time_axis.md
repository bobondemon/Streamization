# 3. 時間軸如何被找出

模型不一定使用 `(B,C,T)`；RNN 常用 `(B,T,C)`，layout op 也會移動時間軸。
Streamization 不靠維度名稱猜測，而是做控制變因實驗。

## 多次 ShapeProp

`run_shape_props()` 至少執行以下 runs：

1. **base**：原始長度 `L`。
2. **longer**：優先嘗試 `2L`；失敗時搜尋其他 step，或使用 `length_step`。
3. **batch**：若啟用 batch tracking，把 batch size 加一。
4. 再跑一次 base，將 FX node metadata 還原。

對每個 tensor output，比較 base 與 longer shape。只有一個 dimension 改變時，它就是
time dimension：

```text
(2, 8, 32) -> (2, 8, 64)  => time_dim = 2
(2, 32, 8) -> (2, 64, 8)  => time_dim = 1
(2, 4, 32) -> (2, 8, 64)  => 錯誤：時間與其他維度糾纏
```

0 個 dimension 改變表示輸出不帶時間，例如 weight 或 scalar；rank 改變、兩個以上
dimension 改變，則無法唯一追蹤。

同樣方法以 batch+1 找 batch dimension。不過 batch tracking 是報告與 state shape
具體化的輔助資訊；若模型硬編碼 batch size，它會 warning 後停用，而不是阻止主要分析。

## 為何 longer run 可能不是 2L

某些 skip connection 只在 `L0 + kP` 的長度成立。若 `2L` 不合法，程式會嘗試由
2、3、5 因數組成的 candidate steps。已知週期時，應直接傳：

```python
result = streamize(gm, x, length_step=256)
```

這表示第二次 run 用 `L+256`，不是限制實際串流 chunk 必須為 256。

## ShapeRuns 與延後錯誤

每個 node 的 `ShapeRuns` 保存 base、longer、batch shape tree、dtype、推得的 axes 與
可能的 `AxisTrackingError`。部分 axis error 會延後到 handler 執行後再拋出，讓專用
handler 有機會回報更有意義的「不支援此 op」理由。

Tuple output 會保留樹狀 axis，例如 RNN 的 `(y, h_n)`；後續 `getitem` handler 才選出
真正的時間輸出或 final state。

## Handler 規格仍須通過 `_check`

找出 axis 後並不能證明 handler 寫對。`_check()` 會比較 base/longer 的真實輸出長度
與 `TemporalSpec` 的規則：

```text
WINDOW: floor((L + pl + pr - k_eff) / s) + 1
CONVT:  (L - 1)s - 2p + k_eff + output_padding
UPSAMPLE: L * f
```

因此自訂 handler 即使把 axis 判對，若 `pl` 或 stride 填錯，仍會在分類階段被攔下。

## 邊界與錯誤

- 第一個 example argument 必須是帶時間的 tensor。
- 目前主要分析假設單一時間輸入；額外常數參數可以存在。
- `flatten` 若把 time 與 channel 合併，會得到 entangled axis。
- `x.size(time_dim)` 產生的動態整數只允許流向 reshape/view/expand 等 shape 運算，
  不能參與一般資料計算。

這一階段回答的是「時間在哪裡」；下一章的 Kind 才回答「op 對時間做了什麼」。

