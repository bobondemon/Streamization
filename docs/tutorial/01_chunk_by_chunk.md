# 1. 逐塊串流不是把輸入切開而已

離線模型一次看完整序列；串流模型每次只收到一個 chunk。若直接對每塊呼叫原模型，
卷積在 chunk 邊界會遺失前文，右 padding 也會被錯誤地套用在每個 chunk 尾端。

以 kernel 3、無 padding 的卷積為例，紫框中的視窗可能跨越 chunk 邊界。FIFO 把上一個
chunk 仍會被未來視窗使用的尾端保存下來：

![WINDOW 跨 chunk FIFO 演進：舊 FIFO 與新 chunk 串接，完整視窗產生輸出，尾端寫回 state](assets/window_fifo.svg)

圖中的第一次呼叫將 `x3,x4` 寫回 FIFO；第二個 chunk 抵達後，`[x3,x4,x5]` 便能產生
`y3`。因此邊界兩側的 frame 與離線完整序列使用完全相同的視窗。

正確的串流執行需要三件事：

1. **state**：保留上一塊尚未被消耗的 frame。
2. **只發出已確定的輸出**：若視窗仍缺未來 frame，就暫時不輸出。
3. **flush**：只有資料流確定結束時，才加入離線模型定義的右 padding 並排空狀態。

## Streamization 產生的執行介面

`streamize()` 回傳的 `StreamizeResult` 包含兩張 FX 圖：

```python
from streamization import streamize

result = streamize(model.eval(), example_input, time_dim=-1)
states = result.init_state()

out = result.forward_gm(chunk, *states)
y_chunk, states = out[0], list(out[1:])

out = result.flush_gm(empty_chunk, *states)
y_tail = out[0]
```

一般使用者不必手動管理 tuple；`result.runner()` 封裝了這項工作：

```python
runner = result.runner()
y0 = runner.feed(chunk0)
y1 = runner.feed(chunk1)
y2 = runner.flush()  # flush 後 runner 也會 reset
```

## Warm-up 與 ragged output

第一個 chunk 抵達時，深層節點可能還沒有足夠輸入形成完整視窗，因此一次 `feed()`
不保證產出固定數量的 frame。這不是遺失資料，而是輸出尚未成熟。選用 `min_hop`
的倍數作為 hop，可使 warm-up 後每次呼叫的 shape 穩定；第 8 章會推導原因。

## 等價性的精確說法

令 `F` 為原始離線圖，`G_feed` 與 `G_flush` 為產生的新圖。若
`x = concat(c0, c1, ..., cn)`，則應有：

```text
concat(G_feed(c0), ..., G_feed(cn), G_flush()) ≈ F(x)
```

「約等於」只來自浮點運算順序；shape、frame 順序與 padding 語意必須完全一致。
[`verify_equivalence`](../../streamization/runner.py) 會測試這個契約，而且會拒絕以幾乎
全零的輸出造成沒有意義的 `allclose` 通過。

下一章先看整個轉換管線，再深入每個步驟。

