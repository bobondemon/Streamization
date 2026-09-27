# 13. Runner 與 Report

圖已建好後，Runner 管理 runtime state；Report 則把分析結果翻成可檢查的工程指標。

## StreamRunner

```python
result = streamize(model.eval(), example)
runner = result.runner(batch_size=example.shape[0])

y0 = runner.feed(chunk0)
y1 = runner.feed(chunk1)
y_tail = runner.flush()
```

`feed()` 呼叫 `forward_gm(chunk, *states)`，把回傳 tuple 第一項交給使用者，其餘項存成
下次 state。`flush()` 建立零時間長度 input，呼叫 `flush_gm`，然後 reset。

`run(x, hop=...)` 可自動切固定 hop；也可傳 `chunk_sizes` 測試不規則切塊。多輸出模型
由 `output_time_dims` 決定各 leaf：帶 time axis 的沿該軸串接，不帶時間的取最後一次。

## 等價性驗證

```python
from streamization.runner import verify_equivalence

worst = verify_equivalence(
    gm, result, x,
    hops=(1, result.min_hop, 2 * result.min_hop, x.shape[-1]),
)
```

驗證內容包括：

- streamed 與 offline output tree leaf 數量一致。
- 每個 tensor shape 完全一致。
- 數值通過 `torch.allclose`。
- 浮點 reference output 必須大到足以排除「全零也會因 atol 通過」的假陽性。

除了固定 hop，測試也應包含數組隨機 chunk sizes；只有單一 chunk 通過不能證明 state
邊界處理正確。

## Report 的 node 欄位

`print(result.analysis)` 顯示：

- `k,s,pl,pr`：局部 WINDOW/CONVT 參數。
- `S, rate, a, b, rf, lookahead`：累積時間分析。
- `in/call`, `out/call`：選定 hop 的期望 frame 數。
- `state_frames`, `keeping_bytes`：此 node 擁有的持久 state。
- `live_bytes`：執行到此原始 node 對應子圖時的 working-set 估計。

摘要另有 `min_hop`、總 RF/lookahead、keeping buffer 與 working buffer peak。

## Branch alignment 與機器可讀輸出

對每個 SYNC，Report 列出各分支 `[a,b]`、center、穩態／最大 delay。Center 不同會標示
由 delay line 重新對齊。

`result.analysis.to_dict()` 提供相同資訊，適合寫 JSON、做部署檢查或比較模型版本：

```python
import json

with open("analysis.json", "w") as f:
    json.dump(result.analysis.to_dict(), f, indent=2)
```

## Report 不是正確性證明

Report 可協助看出異常 rate、巨大 buffer 或 branch delay；真正的數值契約仍要用多種
chunking 執行 `verify_equivalence()`。反過來，數值測試通過也不代表 buffer/latency
符合部署預算，兩者應一起檢查。

