# 11. Recipe 與 EmitCtx

Handler 已描述 op 的時間語意，為什麼還需要 recipe？因為知道「這是 WINDOW」仍不足以
知道如何在新 FX graph 中呼叫特定 module/function。

## Handler 與 recipe 的責任邊界

```text
Handler(NodeCtx) -> TemporalSpec
  回答：這個 op 對時間做什麼？

Recipe(EmitCtx) -> FX Node（CONVT 為 ConvtOut）
  回答：builder 準備好輸入後，核心 op 要如何發射？
```

Handler 在 `classify_graph()` 執行；recipe 在 `build_graphs()` 執行。中間隔著 RF、
counts 與 state planning。

![NodeCtx、Handler、Analysis、Builder、EmitCtx 與 Recipe 的三階段泳道圖](assets/context_pipeline.svg)

黃色框雖然都是 context，所處階段與權限完全不同：`NodeCtx` 聚合分類所需的原圖資訊；
`EmitCtx` 只暴露在新圖發射核心 op 所需的能力。中間紫色的 state planning 不屬於兩者。

## EmitCtx 是建圖階段的受限工作桌

[`EmitCtx`](../../streamization/registry/recipes/emit.py) 只活在單次 recipe 呼叫，主要欄位：

- `node`：原始 FX op node，提供 target/命名與 copy 來源。
- `spec` / `recipe_args`：handler 留下的規格與 recipe 私有參數。
- `x`：builder 已準備好的輸入；WINDOW 通常是 FIFO+chunk 並補足最小 kernel 長度。
- `src`：部分 recipe 重發原 node 時要被 `x` 替換的原始時間輸入。
- `final`：目前正在建 forward 或 flush 圖。

常用建圖 API：

- `call_module()`、`call_function()`、`copy_node()`。
- `lookup()` 將原圖 node 換成新圖 node；`value()` 同時接受 literal。
- `module()` / `submodule()` 讀原始 module。
- `new_module()` 安裝唯一命名的 wrapper；`keep_module()` 保留原 module。

它刻意不暴露 raw root，也不提供 FIFO/state 操作，防止 recipe 越過抽象邊界。

## Registry 如何連接兩半

Handler 在 `spec.recipe_args["type"]` 留下標籤，例如 `"conv_module"`。Builder 以
`(Kind.WINDOW, "conv_module")` 查 recipe table。這套 key 與 handler 的 function/
method/module dispatch 是兩個不同階段的 registry。

目前 recipe table 只服務：

- `WINDOW`：回傳完整、尚未 narrow 的 output node。
- `UPSAMPLE`：回傳 output node。
- `CONVT`：回傳 `ConvtOut(full, bias_module, bias_args)`，讓 builder 在 overlap-add
  之後才加 bias。

RNN、SYNC、CROP 的 state machine 直接內建在 builder，並非每個 Kind 都有 recipe。

## NodeCtx 與 EmitCtx 對照

- `NodeCtx` 看原圖、shape runs、上游分析；產生**描述**，不發圖。
- `EmitCtx` 看新 builder、prepared input、recipe args；產生**子圖**，不規劃 state。
- 前者每個原 node 在分類時一次；後者對有 recipe 的 node 在 forward/flush 各一次。

Recipe 絕不能原地修改原始 submodule，因為它會執行兩次且兩張圖共享 root；應包裝後以
`new_module()` 安裝。

