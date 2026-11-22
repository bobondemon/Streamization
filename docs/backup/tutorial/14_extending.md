# 14. 擴充自訂算子

擴充前先判斷算子屬於哪一類：

- 純逐 frame、沒有時間混合：`register_pointwise()`。
- 可用現有 Kind 表達：寫 handler；WINDOW/CONVT/UPSAMPLE 通常再寫 recipe。
- 全新的 state machine：需要修改 analysis 與 builder，不是註冊 recipe 就足夠。

## 完整例子：causal average window

下列 module 計算最近 `k` 幀平均。離線版本先 left-pad，再 avg pool；串流 recipe 不可
重複 padding，因為 builder 的 FIFO 已承擔歷史。

```python
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from streamization import Kind, streamize
from streamization.registry import (
    EmitCtx, const_spec, handler_for, recipe_for, scoped,
    single_time_input, window_spec,
)
from streamization.runner import verify_equivalence


class CausalAvgPool1d(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.avg = CausalAvgPool1d(4)

    def forward(self, x):
        return torch.relu(self.avg(x))


class LeafTracer(fx.Tracer):
    def is_leaf_module(self, m, name):
        return isinstance(m, CausalAvgPool1d) or super().is_leaf_module(m, name)


model = Model().eval()
gm = fx.GraphModule(model, LeafTracer().trace(model))
x = torch.randn(1, 2, 32)

with scoped():
    @handler_for(CausalAvgPool1d)
    def causal_avg_spec(ctx):
        src, t = single_time_input(ctx)
        if src is None:
            return const_spec(ctx)
        k = ctx.module.k
        return window_spec(
            ctx, t, k, 1, 1, k - 1, 0, 0.0, 0,
            {"type": "causal_avg", "k": k},
        )

    @recipe_for(Kind.WINDOW, "causal_avg")
    def causal_avg_emit(ec: EmitCtx):
        return ec.call_function(
            F.avg_pool1d,
            (ec.x, ec.recipe_args["k"], 1),
        )

    result = streamize(gm, x)
    error = verify_equivalence(gm, result, x, hops=(1, 3, 8, 32))
    print("max error:", error)
```

## 每一段各自保證什麼

Handler：

- 從 `NodeCtx` 取得 time input 與 module 的 `k`。
- 宣告 `k_eff=k, s=1, pl=k-1, pr=0`。
- 以 `recipe_args["type"]="causal_avg"` 連到 recipe。

Recipe：

- 接收 `ec.x`，其中已包含 `k-1` 個歷史 frame。
- 只發射 avg pooling 核心，不再次 left-pad。
- 回傳完整 output；builder 之後才依成熟數 `n_out` narrow 並更新 FIFO。

`scoped()` 在區塊結束時還原 handler 與 recipe tables，適合測試；正式應用可在套件載入
時註冊。Registry priority 由小到大依序是 user、forbidden、builtin、fallback，所以
使用者註冊可覆蓋內建規則。

## Pointwise 的簡化路徑

若自訂 module 確實逐 frame 運算且不混合 time dimension：

```python
from streamization.registry import register_pointwise

register_pointwise(MyActivation)
```

不要用它註冊 convolution、normalization over time 或任何依賴鄰近 frame 的 op。

## 擴充檢查清單

- 每次 handler 呼叫都建立新的 `TemporalSpec`，不要跨 node 共用可變物件。
- `pl/pr/k/s` 必須符合離線長度公式；shape probe 會驗證。
- Recipe type 必須同時註冊於相同 Kind。
- Recipe 不管理 FIFO、不修改原始 module、不假設固定 chunk size。
- 測試 hop=1、`min_hop`、大於 RF 的 hop、整段輸入與隨機切塊。
- 若有 flush 專屬行為，確認 `ec.final` 的兩張圖都正確。

