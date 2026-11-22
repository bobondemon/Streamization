# 10. Builder 如何產生兩張圖

Analysis 已經決定每個 node 的 Kind、成熟 frame 數與 states；builder 的任務是把這些
決策具體寫成可執行的 FX graph。

## 新圖的函式簽名

兩張圖都採相同協定：

```text
(original_inputs..., state_0, state_1, ...)
  -> (original_output, new_state_0, new_state_1, ...)
```

![Forward graph 與 Flush graph：相同 state 介面，但右 padding、尾端排出與 reset 語意不同](assets/forward_flush.svg)

`_Builder.build()` 先建立原始 placeholders，再按 `Analysis.state_specs` 的固定順序建立
state placeholders，接著按原始圖拓撲序呼叫 `_emit()`。

`env` 將「原始 node」映射到「新圖 node」；`state_in/state_out` 則按 state name 映射。

## 依 Kind，而不是依 op 名稱建圖

```text
CONST / POINTWISE / LAYOUT -> 複製原 op
SYNC                       -> 對齊各分支後複製原 op
WINDOW                     -> FIFO + recipe + narrow
RNN                        -> hidden state 呼叫與更新
CONVT                      -> overlap-add 狀態機
UPSAMPLE                   -> recipe + 去除空輸入補位
CROP_HEAD / CROP_TAIL      -> drop / hold
```

這是 handler 正規化的價值：builder 不必知道所有第三方 class。

## WINDOW 的 emitted 子圖

一般 forward：

1. `buf = cat(old_fifo, x)`。
2. 算 `n_out = max(0, floor((len(buf)-k_fwd)/s)+1)`。
3. 若長度小於 `k_eff`，暫補到可安全呼叫 PyTorch op 的最小長度。
4. 把 prepared input 交給 recipe。
5. narrow recipe 完整輸出到 `n_out`。
6. 保留未消耗尾端成為新 FIFO。

Flush builder 的差異是先補 `pr`，以 `k_eff` 計數，並避免 `kernel < stride` 時把消耗
位置移到 buffer 之外。

## 為何長度運算也要進 FX graph

Warm-up、任意 chunk size、空 chunk 會使長度在 runtime 改變，所以 builder 以
`size`、`add`、`floordiv`、`max`、`narrow` 等節點發射動態整數算術，而非把 example
shape 常數寫死。

## 原圖不被原地修改

`build_graphs()` 分別執行 `final=False` 與 `final=True` 的 builder，產生 forward/flush
圖；兩者共享一個 module root dict。Recipe 新增 wrapper 時必須透過唯一命名介面，
否則第二張圖會覆蓋第一張圖的 module。

in-place 寫入在分析之前就由 `inplace.out_of_place` 處理：之後的讀取改接到該次寫入，
`relu_` 這類 activation 換成 out-of-place 版本，其他寫入先 `clone` 運算元（無法這樣表達的寫入，例如之後透過 view 讀到，會指名 node 拒絕）；
inplace module 則由 builder 複製並關閉 `inplace`，避免 state 或共用 activation 被意外修改。

## Flush 不是「再餵一塊零」

Runner 傳入零長度 tensor只是滿足原始 input placeholder。真正的結尾語意存在 flush
圖：各 WINDOW 在各自層級加入右 padding，ConvTranspose 排出 tail/hold，crop-tail
捨棄尾端。只在網路輸入端補零無法等價取代這件事。

