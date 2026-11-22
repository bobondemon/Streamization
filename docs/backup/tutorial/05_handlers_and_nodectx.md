# 5. Handler 與 NodeCtx

Handler 回答一個問題：「原始 FX node 對時間軸做了什麼？」它不配置 buffer、不發射
新圖，也不執行 streaming 計算。

## Dispatch 流程

Registry 分別保存 function target、method name、module type 三種 handler table。
`extract(ctx)` 依 `node.op` 查表：

```text
call_module   -> 以 isinstance(module, registered_types) 比對
call_function -> 以 node.target 查表
call_method   -> 以 method name 查表
```

未知 op 不會因為 input/output shape 相同就被默認成 pointwise；使用者必須明確
`register_pointwise()` 或提供 handler，避免靜默產生錯誤串流語意。

## NodeCtx 是分析階段的唯讀工作桌

每處理一個 node，`classify_graph()` 都建立短生命週期的
[`NodeCtx`](../../streamization/registry/handlers/context.py)。它聚合了 handler 所需資訊：

- `node`：目前的原始 FX node。
- `gm`：原始 `GraphModule`，可由 `ctx.module` 取得 module。
- `infos`：拓撲序中已完成分類的上游 `NodeInfo`。
- `runs`：目前 node 的 ShapeRuns。

常用方法分三類：

```text
讀參數: ctx.arg(...), ctx.module
讀輸入: ctx.info(arg), ctx.in_time(arg), ctx.in_shape(arg), ctx.time_args()
讀輸出: ctx.out_shape, ctx.out_time_dim, ctx.out_rank
```

由於圖按拓撲序處理，handler 可以讀上游規格，但不能讀尚未處理的下游資訊。
`ctx.err(reason)` 建立 `UnsupportedOpError`，適合表達「語意上不能串流」；軸遺失或
規格與 shape 不一致則使用 `AxisTrackingError`。

## 以 Conv1d handler 為例

內建 WINDOW handler 大致做以下工作：

1. `single_time_input(ctx)` 確認唯一帶時間的輸入及其 time dimension。
2. 由 input rank 與 op 維度找出 kernel tuple 中的 time index。
3. 從 module 讀 kernel、stride、dilation、padding。
4. 拒絕非 zero padding mode 等不支援設定。
5. 回傳 `window_spec(...)`，並在 `recipe_args["type"]` 寫入建圖標籤。

```python
return window_spec(
    ctx, t, k, s, d, pl, pr, 0.0, kernel_index,
    {"type": "conv_module", "target": ctx.node.target, "nd": 1},
)
```

Handler 不計算「需要保存幾個 frame」；`analyze()` 會以這份 spec 和 `N(T)` 統一推導。

## 多輸入 op 為何會變成 SYNC

`elementwise_spec()` 檢查 broadcasting 與 time-axis 位置。只有一個時間輸入時是
`POINTWISE`；有兩個以上不同時間輸入時是 `SYNC`。即使原始 op 只是 `operator.add`，
它也可能需要 delay line，因為兩個分支抵達 add 的成熟進度不同。

## Handler 與下一階段的邊界

```mermaid
flowchart LR
  Original["原始 FX node"] --> NodeCtx
  Shapes["ShapeRuns"] --> NodeCtx
  Upstream["上游 NodeInfo"] --> NodeCtx
  NodeCtx --> Handler
  Handler --> Spec["TemporalSpec"]
  Spec --> Check["_check 長度公式"]
  Check --> Analysis
```

這個邊界使同一套 WINDOW 分析可服務 conv、pool、pad 與第三方算子。第 11、14 章會說明
handler 留下的 `recipe_args` 如何在更晚的建圖階段找到 recipe。

