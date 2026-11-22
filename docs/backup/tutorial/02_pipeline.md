# 2. 完整轉換管線

主入口 [`streamize()`](../../streamization/__init__.py) 很短，因為它只負責串接四個階段：

```mermaid
flowchart TB
  Input["nn.Module / GraphModule + example input"]
  Trace["fx.symbolic_trace"]
  Classify["classify_graph"]
  Analyze["analyze"]
  Build["build_graphs"]
  Result["StreamizeResult + Report"]
  Input --> Trace --> Classify --> Analyze --> Build --> Result
```

若輸入已是 `GraphModule` 就不再 trace。這很重要：需要把自訂 module 保留為 leaf
以交給自訂 handler 時，應先自行 trace，再傳入 `streamize()`。

分類之前，`inplace.out_of_place` 會先把圖跑一次，把 in-place 寫入改成看得見的資料流
（做不到就指名 node 拒絕），所以後面各階段只需要看資料流。自行 trace 時要留意：
`fx.symbolic_trace` 會把 tensor 的 `+=` 記成普通的加法，這種寫入只有傳 `nn.Module` 時才偵測得到。

## 階段一：classify_graph

[`axis.py`](../../streamization/axis.py) 先以不同 sequence length 執行 ShapeProp，辨認每個
node 輸出的 time/batch dimension；再按拓撲順序為每個 node 建立 `NodeCtx`，交由
registry 找到 handler。Handler 回傳 `TemporalSpec`，例如：

```text
Conv1d(k=5, stride=2, padding=2)
  -> Kind.WINDOW, k_eff=5, s=2, pl=2, pr=2
```

注意：shape probing **不會猜 Kind**。它只觀察哪個 dimension 隨長度改變；Kind 是
handler 根據 op 語意宣告的。`_check()` 再用實際 shape 變化驗證 handler 的長度公式。

輸出為 `dict[node_name, NodeInfo]`。此時 `NodeInfo` 已有 shape、dtype、axis 與
`TemporalSpec`，但還沒有 receptive field 或 state。

## 階段二：analyze

[`analysis.py`](../../streamization/analysis.py) 對已分類圖做兩遍拓撲分析：

1. 傳播 `[S,a,b]`，計算 frame rate、receptive field、lookahead，並檢查多分支 rate。
2. 模擬 `N(T)`，求每個節點看過 `T` 個輸入 frame 時能發出多少 frame，據此建立
   FIFO、delay line、overlap tail、RNN hidden state 等 `StateSpec`。

它也計算 `min_hop`、每次呼叫的期望輸入／輸出 frame 數。

## 階段三：build_graphs

[`builder.py`](../../streamization/builder.py) 不修改原圖，而是各建一張新圖：

- `forward_gm`：一般 chunk，禁止把右 padding 當作序列結尾。
- `flush_gm`：序列結束，補右 padding、吐出扣留內容並清空可變長 state。

兩張圖具有相同的 state placeholder/return 順序，並共享同一份 module/parameter root。

## 階段四：Result、Report 與 Runner

`StreamizeResult` 集中保存兩張圖、`state_specs`、hop 與輸出 time dimensions。
`Report` 把分析結果轉成 node 表、branch alignment 與 buffer 指標；`StreamRunner`
則在每次 `feed()` 之間攜帶 states。

## 資料如何一路變形

```mermaid
flowchart LR
  FXNode["FX Node"] --> NodeCtx
  NodeCtx --> Handler
  Handler --> TemporalSpec
  TemporalSpec --> NodeInfo
  NodeInfo --> RF["S / a / b / N(T)"]
  RF --> StateSpec
  StateSpec --> Builder
  Builder --> GraphModules
```

接下來依序拆解這條資料流。

