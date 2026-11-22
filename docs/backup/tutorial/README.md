# Streamization：從離線 FX 圖到逐塊串流

這套教學從「為什麼離線模型不能直接切塊執行」開始，逐步拆解 Streamization 如何分析
`torch.fx.GraphModule`、規劃狀態，最後產生可逐塊執行且能 `flush()` 的新圖。

## 先備知識

- PyTorch tensor、`nn.Module`
- `torch.fx` 的 node、graph、`GraphModule`
- convolution 的 kernel、stride、padding

不必先懂 receptive field 或編譯器；相關概念會從一維例子推導。

## 閱讀地圖

1. [逐塊串流的契約](01_chunk_by_chunk.md)
2. [完整轉換管線](02_pipeline.md)
3. [時間軸如何被找出](03_time_axis.md)
4. [Kind 與三種規格物件](04_kinds_and_specs.md)
5. [Handler 與 NodeCtx](05_handlers_and_nodectx.md)
6. [Receptive field：S、a、b](06_receptive_field.md)
7. [多路徑與對齊](07_multipath.md)
8. [N(T) 與 min_hop](08_counts_and_min_hop.md)
9. [StateSpec 與 buffers](09_state_and_buffers.md)
10. [Builder 如何產生兩張圖](10_builder.md)
11. [Recipe 與 EmitCtx](11_recipes_and_emitctx.md)
12. [RNN、ConvTranspose、Upsample、Crop](12_other_kinds.md)
13. [Runner 與 Report](13_runner_and_report.md)
14. [擴充自訂算子](14_extending.md)
15. [限制、錯誤與完整案例](15_limits_and_examples.md)

建議第一次依序閱讀；只想擴充 op 的讀者可先讀第 2、4、5、10、11、14 章。

## 一張圖看全貌

```mermaid
flowchart LR
  Offline["offline GraphModule"] --> Axis["Shape probes + handlers"]
  Axis --> Infos["NodeInfo + TemporalSpec"]
  Infos --> Analysis["RF / counts / states"]
  Analysis --> Builder["Builder"]
  Builder --> Forward["forward_gm"]
  Builder --> Flush["flush_gm"]
  Forward --> Runner["StreamRunner"]
  Flush --> Runner
```

## 貫穿全書的心智模型

- **Handler** 說明原始 op 的「時間語意」。
- **Analysis** 計算每個輸出何時成熟、必須保留多少狀態。
- **Builder** 依規格把狀態操作寫成新 FX graph。
- **Recipe** 只負責在 builder 已準備好的輸入上發射核心計算。
- **Runner** 在呼叫之間保存 state，最後用 `flush()` 補完序列尾端。

最重要的正確性條件是：對同一完整輸入，任意合法切塊後的所有輸出加上 flush
結果，必須與離線模型輸出同 shape 且數值近似相等。

