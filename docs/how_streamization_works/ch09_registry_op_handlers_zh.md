# 第 9 章 — Op registry：每個 op 的 handler

[← 回大綱](table_of_content_zh.md) · English: [ch09_registry_op_handlers.md](ch09_registry_op_handlers.md) · 下一章：[第 10 章 — 分析 pass 1](ch10_analysis_rf_pass_zh.md)

## 目標

* 了解 handler 的契約：拿到一個 node 的 `NodeCtx`，回傳描述它沿時間行為的 `TemporalSpec`，否則丟出 `UnsupportedOpError`。
* 依序讀懂 `registry.py` 的每個 handler 家族：elementwise、layout、window（conv / pool / pad）、transposed conv、upsample、RNN、`getitem` / `getattr` / `size`、帶 `dim` 的 op、禁止表。
* 知道 `extract` 如何依 node 的種類查表分派，以及 `register_pointwise` / `register_handler` 如何擴充 library。

先備知識：[第 2 章](ch02_torch_fx_primer_zh.md)（`node.op` 與 `node.target`）、[第 7 章](ch07_pipeline_and_data_structures_zh.md)（十一種 `Kind` 與 `TemporalSpec` 欄位）、[第 8 章](ch08_axis_tracking_zh.md)（`ShapeRuns`、`classify_graph` 何時呼叫 handler、`_check`）。

## 1. 觀念

### 1.1 handler 決定什麼

第 8 章的三次 shape run 告訴我們每個 node 的時間軸在哪一維，但這還不夠。以 `nn.Conv1d(2, 2, 3, dilation=2, padding=2)` 為例：shape run 只看到輸出長度隨輸入從 20 變成 40，看不出 kernel 是 3、dilation 是 2、左右各 pad 2 幀 — 而第 3 章的 receptive field 公式與第 6 章的 FIFO 都需要這些數字。它們只能從 op 本身讀出來：module 的屬性（`m.kernel_size`）、functional 呼叫的引數（`F.conv1d(x, w, stride=2)`）、或輸入的 shape（`F.conv1d` 的 kernel 大小要從權重的 shape 讀）。

「從 op 讀出數字」就是 handler 的工作（`registry/__init__.py:1-4`）。handler 是一個函式：輸入一個 `NodeCtx` — 裡面有這個 node、它的輸入已經算好的 `NodeInfo`、以及三次 shape run 的結果（§2.1）— 輸出一個 `TemporalSpec`：`Kind` 加上該 Kind 需要的參數（`WINDOW` 的 `k_eff, s, pl, pr, pad_value`、`CONVT` 的 `p, op`……，第 7 章 §2.2）。如果 op 無法串流，handler 丟出附理由的 `UnsupportedOpError`。第 8 章的 `_check` 接著會用 shape run 驗證 handler 給的數字。

整個 registry 貫穿兩條設計原則：

* **預設拒絕。** 沒有登記在表裡的 module / function / method 一律是錯誤，即使看起來無害 — 一個沒有參數、輸入輸出 shape 相同的 module，內部也可能沿時間做 `cumsum`（`registry/core.py:146-147` 的註解）。確定它沿時間是 pointwise 的話，使用者可以用 `register_pointwise` 主動加入（§2.10）。
* **時間軸必須保持可分離。** 串流時每次只看到一小段幀，所以每個 handler 都要確認這個 op 不會把「不同時間」的幀混在一起：reduction、softmax、`cat`、`Linear`、`matmul`、`LayerNorm`、`GLU` 只有在作用的維「不是」時間軸時才接受；slice 只能把時間軸變成 `x[..., c:]`（丟掉開頭 `c` 幀）或 `x[..., :-c]`（丟掉結尾 `c` 幀）這兩種形式，也就是第 5 章的 `CROP_HEAD` / `CROP_TAIL`。

### 1.2 三張表

`classify_graph` 對每個 node 呼叫 `registry.extract(ctx)`（第 8 章 §2.5）。`extract`（`registry/core.py:129-158`）先看 `node.op`：

* `placeholder`、`get_attr`、`output` 直接在 `extract` 裡處理：graph 輸入是帶時間的 `POINTWISE`（沒有時間軸時是 `CONST`），權重是 `CONST`，`output` 是一個標記 `extra["output"]` 的 `LAYOUT`。
* `call_module` 用 `reg.lookup_module`：一個 `(型別, handler)` 的 list，依序用 `isinstance` 比對，所以子類別也會命中（`nn.RNNBase` 一項涵蓋 `RNN`、`GRU`、`LSTM`）。一個項目可以放一個型別 **tuple** —— 那張廣泛的 activation sweep 就是一個項目涵蓋 27 個型別。
* `call_function` 用 `reg.lookup_function`，key 是函式物件本身（`torch.relu`、`operator.add`、`F.conv1d`）。
* `call_method` 用 `reg.lookup_method`，key 是 method 名稱字串（`"relu"`、`"view"`）。

查不到就丟出「unknown …; use register_pointwise() if it is pointwise along time」。

三張表放在同一個 `Registry` 物件上（`registry/tables.py:42-128`），整個 process 共用的實例是 `registry.REGISTRY`。它在 import 時由 `install_builtins`（`registry/core.py:40-45`）填好一次：先呼叫每個 op 模組的 `install(reg)`，再裝上禁止清單。import 之後有 188 個 function、143 個 method、51 個 module 項目（涵蓋 77 個型別），外加 11 個 recipe（§2.11）。在這 188 個 Python API function 之外，還有數百個給 `torch.export` graph 用的 ATen `OpOverload` 項目（`registry/handlers/aten.py`、`quant.py`）— 每個 overload 一項，所以數量隨安裝的 torch 而定；見 `docs/pt2e.md`。

function 是 192 而不是把清單加總得到的 193：`torch.contiguous_format` 原本在 layout 清單裡，但它是 `memory_format` 列舉值、不可呼叫，永遠不可能是 call target。

### 1.3 一個 handler 的骨架

大多數 handler 都照同樣的四步寫：

1. 找出帶時間軸的輸入：`a, t = single_time_input(ctx)`，`a` 是那個輸入 node，`t` 是它的時間維。
2. 沒有帶時間的輸入就 `return const_spec(ctx)`。例如對權重做的 `F.relu(self.w)`，沿時間不需要做任何事。
3. 讀出 op 的參數，遇到會讓串流不成立的情況就 `raise ctx.err("理由")`。
4. 回傳 `TemporalSpec`；輸出的時間維直接取自 shape run（`ctx.out_time_dim`）。

§2.5 的 `_conv_module` 是這個骨架最完整的例子。

## 2. 程式碼在哪裡

`registry/` 是一個 package，照「教一個 op 需要的兩半」切開：

```
registry/
├── tables.py       三張 handler 表 + recipe 表，以及 priority band
├── core.py         install_builtins、extract、register_* / handler_for / scoped
├── handlers/       這個 op 對時間做了什麼：NodeCtx -> TemporalSpec
│   ├── context.py    NodeCtx
│   ├── helpers.py    spec 建構子與引數讀取
│   ├── names.py      名稱 / 型別清單（純資料）
│   └── window.py  resample.py  recurrent.py  pointwise.py  shape.py     逐 op family
└── recipes/        拿到 buffer 好的 chunk 怎麼算：備妥的輸入 node -> 輸出 node
    ├── emit.py       EmitCtx，與 register_recipe / recipe_for / lookup_recipe
    └── builtin.py    十一個內建 recipe（§2.11）
```

`recipes/` 底下**沒有** `recurrent.py`，這個缺口就是重點：RNN 是唯一沒有 recipe 的 op family（原因見第 13 章 §1.2）。下表的每一列都落在上面某一格裡。

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| handler 的 context | `registry/handlers/context.py:14-88` `NodeCtx` | `in_time`、`in_shape`、`time_args`、`out_time_dim`、`arg` |
| 輔助函式 | `registry/handlers/helpers.py:17-114` `ntuple`、`norm_dim`、`tensor_rank`、`single_time_input`、`const_spec`、`forbidden`、`spatial_index`、`bind_args` | |
| elementwise | `registry/handlers/helpers.py:50-78` `elementwise_spec` | `POINTWISE` 或 `SYNC`；對齊檢查 |
| layout / view | `registry/handlers/helpers.py:81-88` `layout_spec`、`registry/handlers/shape.py:144-146` `_view` | `rewrite_time_size` |
| window op | `registry/handlers/window.py:15-20` `window_spec`、`registry/handlers/window.py:23-48` `_conv_module`、`registry/handlers/window.py:54-97` `_conv_fn`、`registry/handlers/window.py:100-155` pool、`registry/handlers/window.py:158-193` pad | |
| transposed conv | `registry/handlers/resample.py:13-52` `convt_spec`、`_convt_module`、`_convt_fn` | 拒絕 `output_size` |
| upsample | `registry/handlers/resample.py:55-87` `upsample_spec`、`_upsample_module`、`_interpolate_fn` | 只有 nearest、整數倍 |
| RNN | `registry/handlers/recurrent.py:14-39` `_rnn_module` | `extra["outputs"]`、`h0` |
| 索引 / shape 整數 | `registry/handlers/shape.py:18-102` `_getitem`、`registry/handlers/shape.py:105-115` `_getattr`、`registry/handlers/shape.py:124-133` `_size`、`registry/handlers/shape.py:136-141` `_int_arith` | `_int_arith` 負責 `_INT_ARITH_FNS`（`registry/handlers/names.py:20-21`）裡的 `operator.*` 算術，並保留 `dyn_time`，見 §2.8 |
| 帶 `dim` 的 op | `registry/handlers/pointwise.py:25-52` `_dim_op`、`registry/handlers/pointwise.py:105-112` `_linear`、`registry/handlers/pointwise.py:115-136` `_matmul`、`registry/handlers/pointwise.py:251-329` norm / softmax / GLU | |
| 查表 | `registry/handlers/pointwise.py:139-156` `lookup_spec`、`registry/handlers/pointwise.py:159-184` `_embedding*` / `_index_select`、`registry/handlers/pointwise.py:187-198` `_outer` | 以帶時間的 index 查不帶時間的表；見 ch18 §1.3 |
| 表 | `registry/handlers/names.py` 清單；各 op 模組的 `install(reg)` | |
| registry 物件 | `registry/tables.py:42-128` `Registry`、priority band `:23-26` | |
| 擴充 API | `registry/core.py:76-118` `register_pointwise`、`register_handler`、`handler_for`、`scoped` | |
| 分派 | `registry/core.py:120-158` `_lookup_module`、`extract` | |
| recipe | `registry/recipes/emit.py` `EmitCtx`、`registry/recipes/builtin.py` 十一個內建 | §2.11 |

### 2.1 `NodeCtx`

`NodeCtx`（`registry/handlers/context.py:14-88`）把一個 node 和 handler 可能需要的東西包在一起：`node`、`gm`（用來取 submodule）、`infos`（已經處理過的 node 的 `NodeInfo`；`classify_graph` 依拓撲順序處理，所以輸入一定已經在裡面）、`runs`（這個 node 自己的 `ShapeRuns`）。handler 最常問的問題是「這個輸入帶時間嗎？在哪一維？」：

```python
# streamization/registry/handlers/context.py:41-48
def in_time(self, arg) -> Optional[int]:
    """Time dim of an input node's output (None if it carries no time axis)."""
    info = self.info(arg)
    if info is None or info.spec is None:
        return None
    if info.spec.extra.get("outputs") is not None:
        raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
    return info.spec.out_time_dim
```

輸入不是 node（例如常數 `2`）時 `self.info` 回傳 `None`；輸入是 `CONST` 時它的 `out_time_dim` 是 `None`。兩種情況都代表「不帶時間」。第 46-47 行是 RNN 的特例：RNN node 的值是 tuple `(y, h)`，只有 `getitem` 可以從中取值（§2.7）。

其他成員：

* `ctx.in_shape(a, run)`（`registry/handlers/context.py:50-54`）：輸入 `a` 在某次 run（`"base"`、`"longer"`、`"batch"`）的 shape，從該輸入的 `spec.extra["runs"]` 取出（第 8 章 §2.5：每個 node 處理完就把 `ShapeRuns` 存進那裡）。
* `ctx.arg_nodes()` / `ctx.time_args()`（`registry/handlers/context.py:56-67`）：所有輸入 node（包含放在 list 或 kwargs 裡的）/ 其中帶時間的那些，格式是 `[(node, 時間維)]`。
* `ctx.out_shape`、`ctx.out_time_dim`、`ctx.out_rank`（`registry/handlers/context.py:70-81`）：這個 node 自己的輸出，來自 shape run；輸出不是 tensor 時 `out_rank` 是 `None`。
* `ctx.arg(i, name, default)`（`registry/handlers/context.py:83-88`）：讀「第 `i` 個位置引數，或名為 `name` 的關鍵字引數」，所以 `x.sum(1)` 和 `x.sum(dim=1)` 都讀得到。
* `ctx.module`（`registry/handlers/context.py:28-30`）：`call_module` node 的 target 對應的 submodule；`ctx.err(reason)`（`registry/handlers/context.py:32-33`）：建立一個指名這個 node 的 `UnsupportedOpError`。

### 2.2 輔助函式

§1.3 骨架的前兩步用到的兩個函式：

```python
# streamization/registry/handlers/helpers.py:33-47
def single_time_input(ctx: NodeCtx):
    """Return (node, t) for the unique time-bearing input, or (None, None)."""
    ta = ctx.time_args()
    if not ta:
        return None, None
    nodes = {a.name for a, _ in ta}
    if len(nodes) > 1:
        raise ctx.err("more than one time-bearing input for a single-input op")
    return ta[0]


def const_spec(ctx: NodeCtx, **extra) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONST, time_dim=None, out_time_dim=None)
    spec.extra.update(extra)
    return spec
```

`single_time_input` 給只有一個資料輸入的 op 用（conv、pool、RNN……）：若有兩個不同的輸入都帶時間（例如 conv 的權重竟然也是從 `x` 算出來的），就報錯。`const_spec` 建立 `CONST` spec，關鍵字引數放進 `extra`，例如 `const_spec(ctx, dyn_time=True)`。

其餘的輔助函式：

* `ntuple(v, n)`（`registry/handlers/helpers.py:17-22`）：把 `2` 或 `(2,)` 展開成 `(2, 2)`，所以 2-D op 的 `stride=2` 也能用索引 `[ki]` 取值。
* `norm_dim(d, rank)`（`registry/handlers/helpers.py:25-26`）：把負的 dim 轉成正的，`-1` → `rank − 1`。
* `tensor_rank(shape)`（`registry/handlers/helpers.py:29-30`）：shape 的長度；不是 tensor 的 shape 時回傳 `None`。
* `forbidden(reason)`（`registry/handlers/helpers.py:91-96`）：產生一個 handler，「只有」在存在帶時間的輸入時才報錯，所以對權重做 `torch.split` 沒問題。
* `spatial_index(ctx, t, rank, nd)`（`registry/handlers/helpers.py:99-103`）：conv / pool 的參數 tuple 只列空間維，例如 `Conv2d` 的 `kernel_size = (kH, kW)` 對應輸入 `(B, C, H, W)` 的最後 2 維。時間在輸入的第 `t` 維時，它在參數 tuple 裡的位置是 `t − (rank − nd)`，這就是 `TemporalSpec.kernel_index`。時間落在 batch 或 channel 維則報錯。
* `bind_args(ctx, names, defaults)`（`registry/handlers/helpers.py:106-114`）：functional 呼叫的引數可以用位置或關鍵字給，`bind_args` 依參數名稱清單把兩者合成一個 dict。例如 `F.conv1d(x, w, None, 2)` 得到 `{"input": x, "weight": w, "bias": None, "stride": 2, "padding": 0, "dilation": 1, "groups": 1}`。

### 2.3 `elementwise_spec`：pointwise 或 sync

`relu`、`+`、`*`、`torch.where` 這類逐元素的 op 都由 `elementwise_spec` 處理。逐元素 op 沿時間天生是 pointwise（輸出幀 `j` 只用到各輸入的幀 `j`），要檢查的只有各輸入的時間軸有沒有對上：

```python
# streamization/registry/handlers/helpers.py:50-78
def elementwise_spec(ctx: NodeCtx, tensors: Optional[list] = None, check_align: bool = True) -> TemporalSpec:
    """Pointwise op over any number of (broadcasting) tensor inputs."""
    ta = ctx.time_args() if tensors is None else [(a, ctx.in_time(a)) for a in tensors if ctx.in_time(a) is not None]
    if not ta:
        return const_spec(ctx)
    out_t = ctx.out_time_dim
    out_rank = ctx.out_rank
    if out_t is None or out_rank is None:
        raise AxisTrackingError(ctx.name, "time axis lost in elementwise op")
    # every time-bearing input must sit at the same right-aligned position
    for a, t in ta:
        r = tensor_rank(ctx.in_shape(a))
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    # non-time tensor inputs must broadcast (size 1 / absent) along time
    for a in (ctx.arg_nodes() if (tensors is None and check_align) else [x for x in (tensors or []) if isinstance(x, Node)]):
        if ctx.in_time(a) is None:
            shp = ctx.in_shape(a)
            r = tensor_rank(shp)
            if r is None:
                continue
            pos = r - (out_rank - out_t)
            if pos >= 0 and shp[pos] != 1:
                raise UnsupportedOpError(ctx.name, f"input '{a.name}' has no time axis but varies along it (size {shp[pos]})")
    names = {a.name for a, _ in ta}
    kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
    spec.extra["time_inputs"] = [(a.name, t) for a, t in ta]
    return spec
```

先複習 broadcasting：PyTorch 從「最後一維」往前對齊兩個 shape，所以 `(1, 2, T)` 和 `(2, T)` 相加時，兩者的 `T` 對在一起。因此「同一個時間軸」的意思是「離最後一維一樣遠」：rank 為 `r`、時間維為 `t` 的輸入，時間軸離最後一維 `r − t`。

* 第 60-63 行：每個帶時間的輸入的 `r − t` 都要等於輸出的 `out_rank − out_t`；否則某個輸入的時間軸會和另一個輸入的其他維配在一起，丟 `AxisTrackingError`。
* 第 65-73 行：不帶時間的 tensor 輸入（常數、權重）在「時間軸那個位置」`pos` 的大小必須是 1（沿時間 broadcast），或根本沒有那一維（`pos < 0`）。`(1, C, 1)` 的 bias 沒問題；`(1, 1, T)` 的位置表會依絕對幀索引給不同的值，要拒絕。實際上位置表通常在第 8 章的 `2L` run 就因為長度對不上而失敗（§3.4），這裡是第二道防線。
* 第 74-78 行：只有一個帶時間的輸入 → `POINTWISE`；兩個以上不同的帶時間輸入 → `SYNC`（第 4 章：它們可能有不同的延遲，要先對齊）。同一個 node 出現兩次（`torch.cat([x, x], 1)`）只算一個。`extra["time_inputs"]` 記下這些輸入。

參數 `tensors` 與 `check_align` 讓其他 handler 重用這個函式：`_linear` 等只傳入真正的資料輸入 `[a]`；`_dim_op` 對 reduction 關掉對齊檢查（§2.9）。

### 2.4 Layout 與 view

`layout_spec`（`registry/handlers/helpers.py:81-88`）處理 `transpose`、`permute`、`unsqueeze`、`flatten` 這類只搬動維度、不改變數值的 op：要求單一帶時間的輸入，輸出的時間維直接取自 shape run — op 可以把時間軸搬到任何位置，只要它還是獨立的一維。如果時間軸和別的維合併了（`flatten(1)` 把 `(B, C, T)` 變成 `(B, C·T)`），shape run 仍然只看到一維在變，`layout_spec` 分辨不出來；是第 8 章的 `_check` 發現輸出長度不是 `L` 而抓到它（第 7 章練習 E4）。

`_view`（`registry/handlers/shape.py:187-193`）是 `layout_spec` 再加上 `extra["rewrite_time_size"] = True`。原因是 `x.view(B, C, T)` 裡的 `T` 通常是 offline 時從 `x.shape` 取出的整數，甚至是寫死的常數；串流時每次呼叫的長度都不同，所以 builder 會把 shape 裡的時間項換成這次實際的長度 `x.size(t)`（`builder.py:208-220`，第 12 章 §1.5）。

有一種 reshape 不是 layout op：把時間軸與它*內側*的維度合併的，`(…, T, s) → (…, T·s)`。在 row-major 下，輸入幀 `j` 的 `s` 個元素變成輸出幀 `j·s … j·s+s−1`，所以長度乘上 `s`，輸出幀 `o` 只依賴輸入幀 `o // s` — 正是 nearest upsample 的規則。`time_merge_factor`（`registry/handlers/shape.py:151-171`）辨認這種情況（時間外側的維度乘積必須不變，合併區塊之後的維度乘積也是），`_view` / `_flatten` 隨即回傳 `f = s` 的 `Kind.UPSAMPLE` spec 與 `interleave` recipe，重發 reshape 時把時間項設為 chunk 長度乘 `s`。把時間與*外側*維度合併（`(B, C, T)` 的 `flatten(1)`）仍然報錯。這就是 transposed conv 改寫成 sub-pixel 形式後的交錯（`streamization/rewrite.py`、`docs/pt2e.md`）。

### 2.5 Window op

conv、pool、pad 都是 `WINDOW`，最後都經過 `window_spec`：

```python
# streamization/registry/handlers/window.py:15-20
def window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, recipe_args) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec
```

`k_eff = d(k−1)+1` 是 dilation 展開後的 kernel 長度（第 3 章）；原始的 `k`、`d` 留在 `extra` 供除錯。`nn.Conv1d` / `nn.Conv2d` 的 handler 完整走過一次 §1.3 的骨架：

```python
# streamization/registry/handlers/window.py:23-48
def _conv_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        m = ctx.module
        rank = tensor_rank(ctx.in_shape(a))
        ki = spatial_index(ctx, t, rank, nd)
        if m.padding_mode != "zeros":
            raise ctx.err(f"padding_mode='{m.padding_mode}' not supported (only zeros)")
        k = m.kernel_size[ki]
        s = m.stride[ki]
        d = m.dilation[ki]
        if isinstance(m.padding, str):
            if m.padding == "valid":
                pl = pr = 0
            else:  # same
                if s != 1:
                    raise ctx.err("padding='same' with stride != 1")
                total = d * (k - 1)
                pl, pr = total // 2, total - total // 2
        else:
            pl = pr = m.padding[ki]
        return window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki,
                            {"type": "conv_module", "nd": nd, "target": ctx.node.target})
    return h
```

* `_conv_module(nd)` 是一個工廠，`nd = 1` 或 `2` 各產生一個 handler（`registry/handlers/window.py:227-228`）。
* 第 25-27 行：骨架的第 1、2 步。
* 第 29-30 行：`ki` 是時間在 `kernel_size`、`stride` 等 tuple 裡的位置（§2.2 `spatial_index`）。`Conv1d` 永遠是 0；`Conv2d` 時間在 `H` 是 0、在 `W` 是 1。
* 第 31-32 行：`padding_mode` 為 `reflect`、`replicate`、`circular` 時，pad 的內容取自序列裡的其他幀，而不是固定的常數；第 6 章的 FIFO 只能用常數 `pad_value` 當初始內容，所以拒絕。
* 第 36-43 行：`padding="valid"` 就是不 pad；`padding="same"` 依 PyTorch 的方式拆：總共 `d(k−1)`，左邊 `total // 2`，右邊拿剩下的，所以 `k` 為偶數時右邊多一幀。`registry/handlers/window.py:40-41`的 stride 檢查見練習 E1。
* 第 45 行：整數 padding 時左右相同。
* 第 46-47 行：conv 的 `pad_value` 是 0；`recipe_args` 記錄 emit 階段之後要怎麼重新發出這個 op（第 7 章 §2.2、本章 §2.11）。

其他 window handler 只差在數字從哪裡來：

* `_conv_fn(nd)`（`registry/handlers/window.py:54-83`）：`F.conv1d` / `F.conv2d`。用 `bind_args` 讀引數；kernel 大小要從權重的 shape 讀（`wshape[2 + ki]`，權重 shape 是 `(C_out, C_in, kH, kW)`），所以權重必須是 graph 裡的 node（`get_attr`），否則讀不到 shape。
* `_pool_params`（`registry/handlers/window.py:100-111`）：pool 的 `stride=None` 表示等於 kernel。`ceil_mode=True` 在 v1 尚未支援：最後一個不完整的視窗要不要輸出取決於總長度，只有 flush 知道，目前還沒有 recipe 實作這條規則。`AvgPool(count_include_pad=False)` 且時間方向有 padding 也尚未支援：邊緣視窗的除數和中間不同（第 18 章 E2 用支援的 op 改寫它）。
* `_pool_module` / `_pool_fn`（`registry/handlers/window.py:114-155`）：max pooling 的 `pad_value` 是 `-inf`（`registry/handlers/window.py:111`、`registry/handlers/window.py:111`）。第 6 章的 FIFO 用 `pad_value` 填開頭的 `pl` 幀；max 要忽略這些幀，所以要填 max 的單位元素 `-inf`，不能填 0。
* `_pad_spec`（`registry/handlers/window.py:158-175`）：`F.pad` 的 pad tuple 從「最後一維」往前列：`(最後一維的左, 最後一維的右, 倒數第二維的左, 倒數第二維的右, …)`。時間軸離最後一維 `e = rank − 1 − t`，所以時間的那一對是 `pad[2e], pad[2e+1]`（`registry/handlers/window.py:160-163`；tuple 不夠長代表時間方向沒有 pad）。pad 量是 node（動態）、時間方向的 mode 不是 `constant`、或 pad 為負（其實是裁切），都被拒絕。mode 之中，circular 的左 pad 回報為不可串流（它複製序列最後幾幀），其他 mode 回報為 v1 尚未支援。結果是 `k = s = 1` 的 `WINDOW`，`pad_value` 就是 pad 值。

### 2.6 Transposed conv 與 upsample

`convt_spec`（`registry/handlers/resample.py:13-18`）存下 `k_eff, s, p, op`，也就是第 5 章 transposed conv 的四個參數。`_convt_module` 拒絕呼叫時明確傳入的 `output_size`（`registry/handlers/resample.py:27-28`）：它讓輸出長度由呼叫端決定，而不是由輸入長度決定。`_convt_fn`（`registry/handlers/resample.py:39-52`）是 functional 版本。

`upsample_spec`（`registry/handlers/resample.py:55-67`）只接受：`mode` 為 `"nearest"` 或 `"nearest-exact"`、沿時間的 `scale_factor` 是正整數、而且沒有指定 `size`。這時輸出幀 `j` 就是輸入幀 `⌊j/f⌋` 的複本，符合第 5 章的 `UPSAMPLE` 規則。線性插值的輸出幀要混合相鄰兩個輸入幀，目前列在 README 的待辦清單（`README.md:327`）。

### 2.7 RNN

```python
# streamization/registry/handlers/recurrent.py:14-41
def _rnn_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    rank = tensor_rank(ctx.in_shape(a))
    if ctx.info(a).spec.extra.get("folded"):
        return _framewise_rnn(ctx, m, t, rank)
    if m.bidirectional:
        raise ctx.err("bidirectional RNN is not streamable")
    expected_t = (1 if m.batch_first else 0) if rank == 3 else 0
    if t != expected_t:
        raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={m.batch_first}), got {t}")
    h0 = ctx.arg(1, "hx", None)
    h0_attr = None
    if h0 is not None:
        leaves, _ = tree_flatten(h0)
        for l in leaves:
            if not (isinstance(l, Node) and l.op == "get_attr"):
                raise ctx.err("RNN initial state must be None or a constant attribute")
        h0_attr = h0
    is_lstm = isinstance(m, nn.LSTM)
    spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=m.batch_first, out_time_dim=t,
                        recipe_args={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
    spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
    spec.extra["final_state_outputs"] = True
    spec.extra["h0"] = h0_attr
    return spec
```

* 第 20-21 行：時間軸摺進 batch 維的輸入（`(B·T, F, C)`，dual-path RNN 的 intra-frame 路徑；handlers/shape.py `_fold_spec`）交給 `_framewise_rnn`（`:44-57`）。那裡每個 row 是一幀，遞迴沿另一個軸跑，所以這個 RNN 在時間上是 pointwise — 不帶 state 的 `POINTWISE` spec，雙向也可以 — 前提是摺疊的那一維是 RNN 的 *batch* 維，而且沒有 `hx`。
* 第 22-23 行：雙向 RNN 的反向那一半要從序列的最後一幀往回跑，串流時拿不到，拒絕。
* 第 24-26 行：PyTorch 的 RNN 規定時間軸的位置：3-D 輸入在 `batch_first=True` 時是 `(B, T, C)`，否則是 `(T, B, C)`；2-D 輸入（沒有 batch）是 `(T, C)`。第 8 章找到的時間軸必須剛好在那裡。
* 第 27-34 行：初始 state `h0`（第二個引數 `hx`）只能是 `None` 或模型的常數屬性（`get_attr` node）；分析階段會取出它的值，當作串流 state 的初值（第 10 章）。
* 第 38-40 行：RNN node 的值是 tuple `(y, h)`（LSTM 是 `(y, (h, c))`），所以 spec 用 `extra["outputs"]` 記下每個元素的時間維：GRU 是 `[t, None]`（`h` 沒有時間軸），LSTM 是 `[t, (None, None)]`。`final_state_outputs` 標記 tuple 裡不帶時間的元素是「最終 state」。

tuple 本身不能直接給其他 op 使用（`in_time`，`registry/handlers/context.py:46-47`）。`y, h = gru(x)` 會被 trace 成兩個 `getitem` node，由 `_getitem` 的第一個分支處理（§2.8）：`y` 變成 `LAYOUT`，`h` 變成帶 `final_state` 的 `CONST`，而第 8 章 §1.4 的規則只允許 graph 的 `output` 使用它。

### 2.8 `getitem`、`getattr`、`size` 與整數

`operator.getitem`（也就是 `a[i]`）在 graph 裡有三種用途，`_getitem`（`registry/handlers/shape.py:18-102`）依序分成三個分支：

1. **從 tuple 取值**（`registry/handlers/shape.py:25-38`）：輸入的 spec 有 `extra["outputs"]`（RNN）。索引必須是整數；取到帶時間的元素 → `LAYOUT`；取到 `None`（`h`）→ 帶 `final_state` 的 `CONST`；取到 LSTM 的 `(h, c)` → 仍帶 `outputs` 的 `CONST`，之後還要再 `getitem` 一次。
2. **從 shape 取值**（`registry/handlers/shape.py:40-45`）：`B, C, T = x.shape` 會 trace 成一個 `getattr(x, "shape")` node 加三個 `getitem`。`_getattr`（`registry/handlers/shape.py:105-115`）把 `x.shape` 標成 `CONST`，並在 `extra` 記下 `shape_of`（哪一項是時間）和 `rank`；這裡的 `getitem` 若取到時間那一項，就標上 `dyn_time=True`（第 8 章 §1.4 的動態長度）。
3. **索引 tensor**（`registry/handlers/shape.py:47-102`）：先把 `Ellipsis`（`...`）展開成對應數量的 `:`，找出落在時間軸上的那一項（`registry/handlers/shape.py:66-75`；`None` 會插入新維但不對應任何輸入維，所以跳過），其他項記進 `rest_index`（`registry/handlers/shape.py:76-79`）。然後依時間那一項決定：

```python
# streamization/registry/handlers/shape.py:80-102
if isinstance(time_item, int):
    raise ctx.err("integer indexing on the time axis removes it")
if not isinstance(time_item, slice):
    raise ctx.err("unsupported index on the time axis")
st, sp, step = time_item.start, time_item.stop, time_item.step
if any(isinstance(v, Node) for v in (st, sp, step)):
    raise ctx.err("slicing the time axis with a dynamic (data-dependent) bound is not streamable")
if step not in (None, 1):
    raise ctx.err("strided slicing on the time axis is not supported")
out_t = ctx.out_time_dim
if st in (None, 0) and sp is None:
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost in getitem")
    return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)
if st is not None and st != 0 and sp is None:
    if st < 0:
        raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_HEAD, time_dim=t, crop=st, out_time_dim=out_t, extra={"rest_index": rest_index})
if st in (None, 0) and sp is not None:
    if sp >= 0:
        raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_TAIL, time_dim=t, crop=-sp, out_time_dim=out_t, extra={"rest_index": rest_index})
raise ctx.err("slicing the time axis with both start and stop is not supported")
```

時間那一項是 `:` 時（例如 `x[:, 0]`，`0` 落在 channel 維）時間軸還在，只是可能移到別的位置 → `LAYOUT`。`x[..., c:]` 丟掉開頭 `c` 幀 → `CROP_HEAD`；`x[..., :-c]` 丟掉結尾 `c` 幀 → `CROP_TAIL`。其他形式都會依賴總長度或丟掉時間軸，所以拒絕：`x[..., :c]` 只留前 `c` 幀（輸出長度固定，不會隨輸入變長）、`x[..., -c:]` 只留最後 `c` 幀（要等序列結束才知道是哪幾幀）、`x[..., ::2]` 跳著取、`x[..., 0]` 直接拿掉時間軸。`rest_index` 是非時間維的索引（例如 `x[:, :1, 1:]` 的 `(:, :1, :)`），builder 處理完時間之後再套用它（`builder.py:491-495`）。邊界是 node 的切片（`x[..., :x.size(-1)//2]`）與 tensor / boolean 索引也被拒絕（`registry/handlers/shape.py:52-56`、`registry/handlers/shape.py:84-85`）。

`_getattr`（`registry/handlers/shape.py:105-115`）另外把 `.T` / `.mT` 當成 layout，把 `.dtype` / `.device` / `.ndim` 當成普通常數，其他屬性一律拒絕。`_size`（`registry/handlers/shape.py:124-133`）是 method 版：`x.size()` 和 `x.shape` 一樣帶 `shape_of`，`x.size(d)` 在 `d` 是時間維時帶 `dyn_time`。`_numel_method`（`registry/handlers/shape.py:262-264`）也帶 `dyn_time`，因為元素個數含有時間長度。

那整數再經過算術（`T // 2`）之後呢？`operator.add`、`sub`、`mul`、`truediv`、`floordiv`、`pow`、`neg`、`mod` 既能作用在 tensor 上也能作用在 Python 整數上，所以它們列在 `_INT_ARITH_FNS`（`registry/handlers/names.py:20-21`），對應到 `_int_arith`（`registry/handlers/shape.py:136-141`，在 `registry/handlers/shape.py:274-275` 登記）。結果是 tensor 時（`ctx.out_rank` 不是 `None`），`_int_arith` 直接交給 `elementwise_spec`；結果是整數時，它回傳一個 `CONST`，只要有任何輸入帶 `dyn_time`，這個 `CONST` 就也帶 `dyn_time`。所以 `T // 2` 仍然代表時間長度：第 8 章的規則允許它繼續流進整數算術（`axis.py:327`）或 `view`，但會像拒絕 `x * x.size(-1)` 一樣拒絕 `x * (x.size(-1) // 2)`（§3.5）。`C // 2` 得到 `dyn_time = False`，仍是普通的整數。`torch.*` 函式（`torch.add`、`torch.mul` ……）只接受 tensor，所以仍然對應 `elementwise_spec`。

### 2.9 帶 `dim` 的 op

```python
# streamization/registry/handlers/pointwise.py:25-52
def _dim_op(dim_pos: int, allow_none: bool = False, dim_name: str = "dim", is_cat: bool = False, default_dim=None):
    """`default_dim` is the op's own default when the argument is omitted (ATen `glu` / `cat`)."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        if is_cat:
            tensors = list(ctx.node.args[0]) if len(ctx.node.args) > 0 else list(ctx.node.kwargs["tensors"])
            ta = [(x, ctx.in_time(x)) for x in tensors if isinstance(x, Node) and ctx.in_time(x) is not None]
        else:
            tensors = None
            ta = ctx.time_args()
        if not ta:
            return const_spec(ctx)
        a, t = ta[0]
        rank = tensor_rank(ctx.in_shape(a))
        d = ctx.arg(dim_pos, dim_name, default_dim)
        if isinstance(d, (tuple, list)) and len(d) == 0:
            d = None                    # an empty dim list reduces over every dim
        if d is None:
            if allow_none:
                return elementwise_spec(ctx, tensors, check_align=is_cat)
            raise ctx.err("reduction over all dims (including time) is not streamable")
        dims = d if isinstance(d, (tuple, list)) else (d,)
        for dd in dims:
            if isinstance(dd, Node):
                raise ctx.err("dynamic dim argument")
            if norm_dim(dd, rank) == t:
                raise ctx.err("operates along the time axis (not streamable)")
        return elementwise_spec(ctx, tensors, check_align=is_cat)
    return h
```

`_dim_op` 是 reduction、softmax、`cumprod`、`flip`、`cat`、`stack` 共用的工廠。`dim_pos` 是 `dim` 在位置引數中的索引：`x.sum(1)` 與 `torch.sum(x, 1)` 的 node 引數都是 `(x, 1)`，所以是 1；`torch.roll(x, 3, 1)` 是 2。清單 `_REDUCE_FNS` / `_REDUCE_METHODS`（`registry/handlers/names.py:48-59`）記錄每個 op 的 `dim_pos`。

* 沒給 `dim`（`x.mean()`），或是空的 dim list（`torch.amax(x, dim=())`，torch.export 的 graph 就是這樣寫「所有維」）→ 對 reduction 來說是所有維，包括時間，拒絕。（`allow_none` 目前沒有呼叫者傳 `True`。）`default_dim` 給那些省略 `dim` 時有自己預設值的 op — ATen 的 `glu`（`-1`）與 `cat`（`0`）。
* 任一個 dim 正規化後等於時間維 → 「operates along the time axis」。
* 否則交給 `elementwise_spec`。`cat` / `stack` 的多個輸入要沿時間逐幀配對，所以做對齊檢查（`check_align=is_cat`）；reduction 不做，因為拿掉一維之後時間軸離最後一維的距離可能改變：`(B, C, T, F)` 做 `x.mean(3)` 得到 `(B, C, T)`，時間軸的 `r − t` 從 2 變成 1（§3.6）。

其他有維度限制的 handler：

* `_linear`（`registry/handlers/pointwise.py:105-112`）：`Linear` 作用在最後一維，所以時間在最後一維時拒絕 — 那等於把所有幀混成一個向量。
* `_matmul`（`registry/handlers/pointwise.py:115-136`）：兩個運算元都帶時間時，時間必須是兩者的 batch 維（不能是矩陣的兩維之一）而且對齊；只有一個帶時間時，時間不能是被加總的那一維（`x` 的最後一維、`y` 的倒數第二維）。
* `_batchnorm`（`registry/handlers/pointwise.py:251-254`）：training 模式用當下 batch（包含所有幀）的統計量，拒絕；eval 模式是逐元素的仿射變換。
* `_layernorm_module` / `_layernorm_fn`（`registry/handlers/pointwise.py:269-289`）：正規化的是最後 `len(normalized_shape)` 維，時間落在其中就拒絕。
* `_softmax_module`、`_glu_module`（`registry/handlers/pointwise.py:311-329`）：`dim` 是時間就拒絕。

### 2.10 表、分派與擴充

```python
# streamization/registry/core.py:129-158
def extract(ctx: NodeCtx, reg: Registry = None) -> TemporalSpec:
    reg = REGISTRY if reg is None else reg
    n = ctx.node
    if n.op == "placeholder":
        t = ctx.runs.time_dim
        if t is None:
            return const_spec(ctx)
        return TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"placeholder": True})
    if n.op == "get_attr":
        return const_spec(ctx)
    if n.op == "output":
        return _output(ctx)
    if n.op == "call_module":
        m = ctx.module
        h = reg.lookup_module(m)
        if h is None:
            # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
            raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_function":
        h = reg.lookup_function(n.target)
        if h is None:
            raise ctx.err(f"unknown function {getattr(n.target, '__name__', n.target)}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = reg.lookup_method(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
```

這就是 §1.2 的分派，只是改成透過 `Registry` 讀取，而不是三個模組層級的 dict。`reg` 預設是整個 process 共用的 `REGISTRY`；留這個參數是為了讓呼叫端能對自己的 registry 做分派。

**優先序是宣告出來的，不是靠位置。** 每次註冊都指名一個 priority band（`registry/tables.py:23-26`），dict 與 module list 都依 band 解析：

| band | 誰 | 為什麼 |
|---|---|---|
| `P_USER`（10） | `register_pointwise` / `register_handler` | 使用者的項目蓋過所有內建 |
| `P_FORBIDDEN`（20） | 明確拒絕的項目 | 讓它們勝過同型別的泛用 handler |
| `P_BUILTIN`（30） | 內建的逐 op handler | |
| `P_FALLBACK`（40） | 廣泛的名稱 sweep（`_UNARY_FNS` …、activation tuple） | 讓具體的 handler 永遠勝出 |

band 之所以重要，是因為兩種表的慣例相反 —— dict 是「後寫者贏」、module list 是「先命中者贏」—— 而兩者原本都取決於註冊碰巧執行的順序。`torch.reshape` 是最該記住的例子：它同時被 layout 清單掃到，**又**被註冊成 `view`，而 `view` 必須贏，因為它會設 `extra["rewrite_time_size"]`（第 12 章 §1.5）。改用 band 之後，不論哪個 install 先跑 `view` 都會贏，而且有測試鎖住這件事。

同一個 band 內，較晚的 module 註冊會贏 —— 這正是「重新註冊一個修正過的 handler 會覆蓋前一個」的依據。`reg.module` 對型別與 band 都相同的項目是**取代**而不是遮蔽，所以註冊兩次不會再留下兩筆。

```python
# streamization/registry/core.py:76-85
def register_pointwise(target, *, priority: int = P_USER):
    """Declare a function / method name / module type pointwise along time.

    Accepts a tuple of module types too. Returns `target`, so it also works as a decorator:

        @register_pointwise
        class Swish(nn.Module): ...
    """
    _register(REGISTRY, target, elementwise_spec, priority)
    return target
```

`_register`（`registry/core.py:56-68`）依 target 的型別歸檔：字串 → method，`nn.Module` 子類**或它們的 tuple** → module，其餘 → function。`register_handler(target, handler)`（`registry/handlers/context.py:70-72`）與它的 decorator 形式 `handler_for(target)`（`registry/handlers/context.py:75-84`）用同樣的方式註冊你自己寫的 handler；第 18 章的「新增一個 op」就是用它們。

以上都會改動整個 process 共用的 registry，因此會影響之後每一次 `streamize`。`scoped()`（`registry/core.py:105-118`）會把區塊內的所有註冊還原，區塊裡拋例外也一樣：

```python
with scoped():
    register_pointwise(Swish)
    res = streamize(gm, x)
# 離開之後 Swish 又變回未知的 op
```

### 2.11 另一半：recipe

到這裡為止，handler 產出的 `TemporalSpec` 回答的是「**這個 op 對時間軸做了什麼**」：`Kind.WINDOW`、`k_eff = 3`、`s = 2`、`pl = 1`。這些數字足夠第 10、11 章算出 receptive field、每次呼叫的幀數與 state 大小 —— 那些都是純算術。

但真要產生輸出時，光有數字不夠：`k_eff = 3` 沒有告訴任何人**該呼叫哪一個 conv**。所以 handler 在 spec 上多留一張便條，也就是 §2.5 那段程式碼的最後一行：

```python
{"type": "conv_module", "nd": nd, "target": ctx.node.target}
```

`"target"` 說是原圖裡的哪一個 submodule，`"nd"` 說是 1d 還是 2d，而 `"type"` 說**這張便條該交給誰讀**。讀便條的那一半叫 **recipe**。

#### 便條也是查表

recipe 和 handler 放在同一個 `Registry` 裡（§2.10），key 是 `(Kind, 便條的 "type")`。目前有 11 個內建，都在 `registry/recipes/builtin.py`：

| Kind | `"type"` |
|---|---|
| `WINDOW` | `conv_module`、`conv_fn`、`pool_module`、`pool_fn`、`pad`、`unfold` |
| `CONVT` | `convt_module`、`convt_fn` |
| `UPSAMPLE` | `upsample_module`、`interpolate_fn`、`interleave` |

所以「教 library 一個新的 op」是兩件事，而且兩件都只是註冊：一個 handler 說它對時間做了什麼，一個 recipe 說怎麼算它。兩邊都不需要改到 library 的程式碼。

#### recipe 只回答一個問題

builder 會先把這次呼叫要算的那段輸入準備好，才呼叫 recipe。以 WINDOW 為例，準備工作是把 FIFO 裡留下的舊幀接到新 chunk 前面、必要時補長（第 12 章 §1.6）。這一節只需要知道結果：**recipe 拿到一段已經備妥的輸入，回傳算完的輸出**。

recipe 收到一個物件，慣例叫 `ec`。它和 §2.1 的 `NodeCtx` 是同一個角色在兩個階段的版本：

| | `NodeCtx`（§2.1） | `EmitCtx` |
|---|---|---|
| 哪個階段 | `classify_graph`：分類每個 node | `build_graphs`：建出串流 graph |
| 交給誰 | handler | recipe |
| 回答什麼 | 這個 op 對時間軸做了什麼 | 這段備妥的輸入該怎麼算 |
| 產出 | 一個 `TemporalSpec` | 新 graph 上的一個 node |

兩者都是**刻意收窄的介面**：`NodeCtx` 決定 handler 可以問哪些問題，`EmitCtx` 決定 recipe 可以做哪些動作。如果 recipe 直接拿到 builder 本身，第三方每註冊一個 op 就得先讀懂 builder 的內部狀態 —— 「不用改 library」也就名存實亡了。

下面的例子只用到 `ec` 的三個成員：

| 成員 | 是什麼 |
|---|---|
| `ec.x` | 備妥的輸入，是**新 graph 裡的一個 node** |
| `ec.recipe_args` | handler 留的那張便條，也就是 `spec.recipe_args` 這個 dict |
| `ec.call_function(f, args)` | 在新 graph 裡產生一個「呼叫 `f`」的 node，並把那個 node 回傳 |

一個「對最近 `k` 幀取平均」的 op，recipe 可以短成這樣：

```python
@recipe_for(Kind.WINDOW, "causal_avg")
def causal_avg_emit(ec):
    return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))
```

`recipe_for(kind, type)` 是註冊用的 decorator，和 §2.10 的 `handler_for` 是同一個模式。注意這裡**沒有補 padding**：左邊那 `pl` 幀歷史已經在 `ec.x` 裡了，那正是串流取代掉的部分。

#### 為什麼切得這麼窄

recipe 看不到 state、看不到長度，也不知道自己正在建的是 forward 還是 flush graph。這是刻意的：那些事 builder 在呼叫 recipe 的前後已經處理掉了，recipe 只要回答「這段輸入該怎麼算」。正因為這樣，同一個 recipe 可以同時服務兩張 graph（第 12 章 §1.9）。

`ec` 完整有哪些成員、以及為什麼 conv 不能直接呼叫原本的 module 而要先包一層，在第 12 章 §1.7。

#### 兩個例外

* **CONVT 的 recipe 回傳的不只一個 node。** transposed conv 的 bias 必須在 overlap-add **之後**才加，所以 recipe 會把 bias 分開交還給 builder（第 13 章 §1.3）。
* **RNN 沒有 recipe。** 它的 emit 步驟要自己組 hidden state、還要處理空 chunk 的特例，整段都是一次性的，沒有「換一張便條」可以替換的部分（第 13 章 §1.2）。

## 3. 手算範例

以下程式碼依序在同一個 Python session 裡執行（從 repo 根目錄）。

### 3.1 準備

```python
import sys, dataclasses
sys.path.insert(0, "tests")
import torch, torch.nn as nn, torch.nn.functional as F, torch.fx as fx
from helpers import classify, spec_of
from streamization import registry
from streamization.registry import scoped
from streamization.axis import classify_graph
from streamization.errors import UnsupportedOpError, AxisTrackingError

class Seq(nn.Module):                 # 和 tests/test_registry.py:11-18 相同
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)
    def forward(self, x):
        return self.body(x)

class Fn(nn.Module):                  # 把一個 lambda 包成可以 trace 的 module
    def __init__(self, f):
        super().__init__()
        self.f = f
    def forward(self, x):
        return self.f(x)

def show(s):                          # 印出 Kind、時間維，以及不是預設值的欄位
    out = [s.kind.value, f"time_dim={s.time_dim}", f"out_time_dim={s.out_time_dim}"]
    for fd in dataclasses.fields(s):
        v = getattr(s, fd.name)
        if fd.name not in ("kind", "time_dim", "out_time_dim", "recipe_args", "extra") and v != fd.default:
            out.append(f"{fd.name}={v}")
    extra = {k: v for k, v in s.extra.items() if k != "runs"}
    if extra:
        out.append(f"extra={extra}")
    print(" ".join(out))

def last(f, x, time_dim=-1):          # Fn(f) 的最後一個 op（output 的輸入）的 spec
    gm, infos = classify(Fn(f), x, time_dim)
    out = list(gm.graph.nodes)[-1]
    return infos[out.args[0].name].spec

def attempt(label, f, x, time_dim=-1):
    try:
        last(f, x, time_dim)
        print(f"{label:28} -> ok")
    except (UnsupportedOpError, AxisTrackingError) as e:
        print(f"{label:28} -> {type(e).__name__}: {e}")
```

* `classify(module, x, time_dim)`（`tests/helpers.py:8-10`）先 `fx.symbolic_trace`，再呼叫 `classify_graph`，回傳 `(gm, infos)`；`spec_of(infos, name)` 就是 `infos[name].spec`。
* `Seq` 把 module 放進名為 `body` 的 `nn.Sequential`，所以第一層的 node 叫 `body_0`（第 2 章：node 名稱來自 module 路徑）。
* `Fn` 讓我們直接寫 `lambda x: x[..., 2:]` 來試一個 op；`symbolic_trace` 會 trace 進 lambda 裡。`last` 取出這個 op 的 spec，`attempt` 印出成功或錯誤訊息。
* `show` 只印出和 `TemporalSpec` 預設值不同的欄位，並略過第 8 章存進去的 `extra["runs"]`。

### 3.2 Window op

```python
_, infos = classify(Seq(nn.Conv1d(2, 2, 3, dilation=2, padding=2)), torch.randn(1, 2, 20)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Conv1d(1, 1, 4, padding="same")), torch.randn(1, 1, 30)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.MaxPool1d(3, stride=2, padding=1)), torch.randn(1, 2, 30)); show(spec_of(infos, "body_0"))
```

```
window time_dim=2 out_time_dim=2 k_eff=5 pl=2 pr=2 kernel_index=0 extra={'k': 3, 'd': 2}
window time_dim=2 out_time_dim=2 k_eff=4 pl=1 pr=2 kernel_index=0 extra={'k': 4, 'd': 1}
window time_dim=2 out_time_dim=2 k_eff=3 s=2 pl=1 pr=1 pad_value=-inf kernel_index=0 extra={'k': 3, 'd': 1}
```

`k=3, d=2` 得到 `k_eff = 2·2+1 = 5`；`k=4` 的 `padding="same"` 把 `total = 3` 拆成左 1、右 2；max pooling 的 `pad_value` 是 `-inf`。（`s=1` 是預設值，所以前兩行沒有印出來。第二個 conv 執行時 PyTorch 會在 stderr 印一個關於偶數 kernel 的 `padding="same"` 的 `UserWarning`，和本章無關，可以忽略。）

同一個 `Conv2d`，時間先放在 `H`、再放在 `W`：

```python
m = nn.Conv2d(1, 2, (3, 5), stride=(1, 2), padding=(1, 2))
_, infos = classify(Seq(m), torch.randn(1, 1, 20, 16), time_dim=2); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(m), torch.randn(1, 1, 16, 20), time_dim=3); show(spec_of(infos, "body_0"))
```

```
window time_dim=2 out_time_dim=2 k_eff=3 pl=1 pr=1 kernel_index=0 extra={'k': 3, 'd': 1}
window time_dim=3 out_time_dim=3 k_eff=5 s=2 pl=2 pr=2 kernel_index=1 extra={'k': 5, 'd': 1}
```

`kernel_index` 從 `(kernel, stride, padding)` 中挑出 `H` 的那一項 `(3, 1, 1)` 或 `W` 的那一項 `(5, 2, 2)`。

3-D 與 4-D tensor 上的 `F.pad`（`e = rank − 1 − t`）：

```python
show(last(lambda x: F.pad(x, (2, 0), value=1.5), torch.randn(1, 2, 20)))            # e = 0：時間的 pad 是 pad[0], pad[1]
show(last(lambda x: F.pad(x, (0, 0, 3, 1)), torch.randn(1, 2, 20, 5), time_dim=2))  # e = 1：時間的 pad 是 pad[2], pad[3]
```

```
window time_dim=2 out_time_dim=2 pl=2 pad_value=1.5 extra={'k': 1, 'd': 1}
window time_dim=2 out_time_dim=2 pl=3 pr=1 extra={'k': 1, 'd': 1}
```

兩者都是 `k = s = 1` 的 `WINDOW`（`k_eff=1` 是預設值，沒有印出來）。`F.pad` 沒有 `kernel_index`：它的 pad tuple 靠 `e` 定位，不靠空間維的索引。

### 3.3 切片

```python
x = torch.randn(1, 2, 20)
show(last(lambda x: x[..., 2:], x))
show(last(lambda x: x[:, :1, 1:], x))
show(last(lambda x: x[:, :, :-3], x))
show(last(lambda x: x[:, 0], x))
```

```
crop_head time_dim=2 out_time_dim=2 crop=2 extra={'rest_index': None}
crop_head time_dim=2 out_time_dim=2 crop=1 extra={'rest_index': (slice(None, None, None), slice(None, 1, None), slice(None, None, None))}
crop_tail time_dim=2 out_time_dim=2 crop=3 extra={'rest_index': None}
layout time_dim=2 out_time_dim=1
```

`x[:, :1, 1:]` 的時間項 `1:` 變成 `crop=1`，其餘的 `(:, :1, :)` 留在 `rest_index`。`x[:, 0]` 沒有動到時間那一項：它是時間軸從第 2 維移到第 1 維的 `LAYOUT`。

### 3.4 Elementwise

Residual 的 `c(x) + x`、`(1, C, 1)` 的 bias、`(1, 1, T)` 的位置表：

```python
class Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return self.c(x) + x

_, infos = classify(Res(), x); show(spec_of(infos, "add"))
show(last(lambda x: x + torch.ones(1, 2, 1), x))
attempt("x + torch.randn(1, 1, 20)", lambda x: x + torch.randn(1, 1, 20), x)
```

```
sync time_dim=2 out_time_dim=2 extra={'time_inputs': [('c', 2), ('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
x + torch.randn(1, 1, 20)    -> AxisTrackingError: node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (40) must match the size of tensor b (20) at non-singleton dimension 2)
```

`c(x) + x` 有兩個不同的帶時間輸入，所以是 `SYNC`。lambda 裡的 `torch.ones(1, 2, 1)` 在 trace 時就算出來，成為 graph 裡的常數（`get_attr`）；它在時間位置的大小是 1，所以是 `POINTWISE`。位置表在第 8 章的 `2L` run 就失敗了，輪不到 `elementwise_spec` 的`registry/handlers/helpers.py:72-73`。

### 3.5 RNN、transposed conv、upsample 與 shape 整數

```python
class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.GRU(4, 8, batch_first=True)
    def forward(self, x):
        y, h = self.g(x)
        return y, h

_, infos = classify(G(), torch.randn(1, 20, 4), time_dim=1)
for n in ("g", "getitem", "getitem_1"):
    print(n, end=": "); show(infos[n].spec)
_, infos = classify(Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1, output_padding=1)), x); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Upsample(scale_factor=3)), x); show(spec_of(infos, "body_0"))
```

```
g: rnn time_dim=1 out_time_dim=1 batch_first=True extra={'outputs': [1, None], 'final_state_outputs': True, 'h0': None}
getitem: layout time_dim=1 out_time_dim=1
getitem_1: const time_dim=None out_time_dim=None extra={'final_state': True}
convt time_dim=2 out_time_dim=2 k_eff=4 s=2 p=1 op=1 kernel_index=0 extra={'k': 4, 'd': 1}
upsample time_dim=2 out_time_dim=2 f=3 kernel_index=0
```

`y, h = self.g(x)` 被 trace 成 `getitem`（`y`，時間在第 1 維的 `LAYOUT`）和 `getitem_1`（`h`，帶 `final_state` 的 `CONST`）。這裡 `h` 直接回傳給 `output`，所以第 8 章的規則允許。

`B, C, T = x.shape` 與 `view`：

```python
class V(nn.Module):
    def forward(self, x):
        B, C, T = x.shape
        return x.view(B, 2, C // 2, T)

gm, infos = classify(V(), torch.randn(1, 4, 20))
for n in gm.graph.nodes:
    if n.op != "output":
        s = infos[n.name].spec
        print(f"{n.name:10} {n.op:14} {s.kind.value:9} {({k: v for k, v in s.extra.items() if k != 'runs'})}")
```

```
x          placeholder    pointwise {'placeholder': True}
getattr_1  call_function  const     {'shape_of': 2, 'rank': 3}
getitem    call_function  const     {'dyn_time': False}
getitem_1  call_function  const     {'dyn_time': False}
getitem_2  call_function  const     {'dyn_time': True}
floordiv   call_function  const     {'dyn_time': False}
view       call_method    layout    {'rewrite_time_size': True}
```

`x.shape` 是一個 `getattr` node（fx 把它命名為 `getattr_1`，避開 Python 內建的 `getattr`），記下「第 2 項是時間」。三個 `getitem` 中只有第三個（索引 2）是 `dyn_time`，它流進 `view`，這是第 8 章允許的用法；builder 之後會把那一項換成實際長度。`C // 2` 也經過 `_int_arith`（§2.8），但它的輸入都不帶 `dyn_time`，所以是普通的整數（`dyn_time: False`）。

§2.8 的 `_int_arith` 實際運作：`dyn_time` 會經過整數算術傳下去，所以拿長度的一半當數值也會被拒絕。

```python
attempt("x * x.size(-1)", lambda x: x * x.size(-1), x)
attempt("x * (x.size(-1) // 2)", lambda x: x * (x.size(-1) // 2), x)
```

```
x * x.size(-1)               -> UnsupportedOpError: node 'mul': uses the dynamic time length from 'size' (only view/reshape/expand may)
x * (x.size(-1) // 2)        -> UnsupportedOpError: node 'mul': uses the dynamic time length from 'floordiv' (only view/reshape/expand may)
```

第二個訊息點名的是 `floordiv`，也就是 `mul` 實際消費的 node：它從 `size` 繼承了 `dyn_time`。如果沒有這個傳遞，模型會被接受，串流時用「這次 chunk 長度的一半」去乘，結果和 offline 不同。

### 3.6 帶 `dim` 的 op 與一批拒絕範例

先看幾個被接受的：

```python
show(last(lambda x: x.mean(1), x))
show(last(lambda x: torch.cat([x, x], 1), x))
show(last(lambda x: x.mean(3), torch.randn(1, 2, 20, 5), time_dim=2))
```

```
pointwise time_dim=2 out_time_dim=1 extra={'time_inputs': [('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2), ('x', 2)]}
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
```

`x.mean(1)` 拿掉 channel 維，時間軸從第 2 維移到第 1 維。`torch.cat([x, x], 1)` 的兩個輸入是同一個 node，所以是 `POINTWISE` 而不是 `SYNC`。`(1, 2, 20, 5)` 做 `x.mean(3)` 之後，時間仍在第 2 維，但離最後一維的距離從 2 變成 1 — 若做對齊檢查就會誤判，所以 reduction 不做（§2.9）。

然後是一批拒絕範例，每個錯誤都點名是哪個 node：

```python
cases = {
    "x[..., ::2]": lambda x: x[..., ::2],
    "x[..., :5]": lambda x: x[..., :5],
    "x[..., -5:]": lambda x: x[..., -5:],
    "x[..., 2:8]": lambda x: x[..., 2:8],
    "x[..., 0]": lambda x: x[..., 0],
    "torch.cat([x, x], -1)": lambda x: torch.cat([x, x], -1),
    "torch.softmax(x, -1)": lambda x: torch.softmax(x, -1),
    "x.mean()": lambda x: x.mean(),
    "x @ x.transpose(1, 2)": lambda x: x @ x.transpose(1, 2),
    "torch.cummax(x, 1)[0]": lambda x: torch.cummax(x, 1)[0],
    "F.pad(x, (1, 1), 'reflect')": lambda x: F.pad(x, (1, 1), mode="reflect"),
}
for label, f in cases.items():
    attempt(label, f, x)
```

```
x[..., ::2]                  -> UnsupportedOpError: node 'getitem': strided slicing on the time axis is not supported
x[..., :5]                   -> UnsupportedOpError: node 'getitem': x[..., :c] (fixed-length prefix of the time axis) is not streamable
x[..., -5:]                  -> UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., 2:8]                  -> UnsupportedOpError: node 'getitem': slicing the time axis with both start and stop is not supported
x[..., 0]                    -> UnsupportedOpError: node 'getitem': integer indexing on the time axis removes it
torch.cat([x, x], -1)        -> UnsupportedOpError: node 'cat': operates along the time axis (not streamable)
torch.softmax(x, -1)         -> UnsupportedOpError: node 'softmax': operates along the time axis (not streamable)
x.mean()                     -> UnsupportedOpError: node 'mean': reduction over all dims (including time) is not streamable
x @ x.transpose(1, 2)        -> UnsupportedOpError: node 'matmul': matmul mixes the time axis of both operands
torch.cummax(x, 1)[0]        -> UnsupportedOpError: node 'cummax': unknown function cummax; use register_pointwise() if it is pointwise along time
F.pad(x, (1, 1), 'reflect')  -> UnsupportedOpError: node 'pad': pad mode 'reflect' along the time axis is not supported in v1 (only constant)
```

`torch.cummax` 不在任何表裡，所以即使 `dim=1` 不是時間軸也被拒絕 — 這就是「預設拒絕」。`x @ x.transpose(1, 2)` 把時間軸加總掉了，輸出 `(1, 2, 2)` 沒有時間軸；handler 在第 8 章的 `_check` 之前執行，所以錯誤訊息直接說出原因，而不是籠統的「time axis lost」。

### 3.7 `register_pointwise`

仿照 `tests/test_extension_api.py:47-54`：一個 fx 預設會 trace 進去的 module，用自訂的 tracer 讓它保持為 `call_module`（第 2 章的 leaf module），registry 就不認得它。

```python
class Weird(nn.Module):
    def forward(self, x):
        return x * 2

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = Weird()
    def forward(self, x):
        return self.w(x)

class LeafWeird(fx.Tracer):
    def is_leaf_module(self, m, qualname):
        return isinstance(m, Weird) or super().is_leaf_module(m, qualname)

m = M()
gm = fx.GraphModule(m, LeafWeird().trace(m))
try:
    classify_graph(gm, torch.randn(1, 2, 10))
except UnsupportedOpError as e:
    print(type(e).__name__, e)

with scoped():
    registry.register_pointwise(Weird)
    top = registry.REGISTRY.modules[0]
    print(top.types[0].__name__, top.handler.__name__, "priority", top.priority)
    show(classify_graph(gm, torch.randn(1, 2, 10))["w"].spec)
print(len(registry.REGISTRY.modules))
```

```
UnsupportedOpError node 'w': unknown module type Weird; use register_pointwise() if it is pointwise along time
Weird elementwise_spec priority 10
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
51
```

`register_pointwise(Weird)` 把 `(Weird, elementwise_spec)` 歸檔在最上層的 `P_USER` band，之後 `w` 就被當成 pointwise。`scoped()` 在離開時把 registry 還原成 import 時的狀態，所以不會影響 session 的其餘部分 —— 少了它，這次註冊會持續整個 process。

## 4. 練習

**E1.** `nn.Conv1d(1, 1, 4, padding="same")` 得到 `(pl, pr) = (1, 2)`。(a) offline 輸出幀 `j` 讀哪些輸入幀？(b) `_conv_module` 在 `registry/handlers/window.py:40-41` 拒絕 `padding="same"` 搭配 stride ≠ 1。透過 `classify_graph` 有可能走到這個檢查嗎？

<details><summary>參考解答</summary>

(a) 輸出 `j` 的視窗從 padding 後的位置 `j` 開始，對應原始輸入的 `[j − pl, j − pl + k_eff − 1] = [j − 1, j + 2]`，也就是第 3 章的 `a = −1, b = 2`。

(b) 不會。PyTorch 在建構 module 時就拒絕這個組合；就算建構之後把 `stride` 改成 2，第 8 章的 shape run 也會在呼叫 handler 之前先執行模型，PyTorch 丟出的錯誤被 `_Prop` 轉成 `AxisTrackingError`：

```python
try:
    nn.Conv1d(1, 1, 4, padding="same", stride=2)
except ValueError as e:
    print("ValueError:", e)
m = nn.Conv1d(1, 1, 4, padding="same")
m.stride = (2,)
try:
    classify(Seq(m), torch.randn(1, 1, 30))
except AxisTrackingError as e:
    print("AxisTrackingError:", e)
```

```
ValueError: padding='same' is not supported for strided convolutions
AxisTrackingError: node 'body_0': fails when the example input is run (RuntimeError: padding='same' is not supported for strided convolutions)
```

所以 `registry/handlers/window.py:40-41`（以及 `_conv_fn` 的 `:75-76`）只是防禦性的檢查，寫明 `pl, pr` 的算法只在 stride 1 時成立。
</details>

**E2.** 對 `(B, C, T, F)` 形狀的 tensor 做 `F.pad(x, (1, 2, 3, 4))`，但這次指定 `time_dim=1`（時間在 channel 軸）。`_pad_spec` 回傳什麼？

<details><summary>參考解答</summary>

`e = rank − 1 − t = 4 − 1 − 1 = 2`，而 `2e + 1 = 5` 不小於 `len(pad) = 4`，所以時間方向完全沒有 pad：`pl = pr = 0`（`registry/handlers/window.py:161-163`）。這個 pad 只動到第 3 維（`(1, 2)`）和第 2 維（`(3, 4)`）。

```python
show(last(lambda x: F.pad(x, (1, 2, 3, 4)), torch.randn(1, 20, 6, 5), time_dim=1))
```

```
window time_dim=1 out_time_dim=1 extra={'k': 1, 'd': 1}
```

結果仍是 `WINDOW`（`k = s = 1`、`pl = pr = 0`），因為 `_pad_spec` 一律回傳 `WINDOW`；builder 會把時間那一對 pad 歸零（這裡本來就沒有），再用剩下的 pad 重新發出 `F.pad`（`registry/recipes/builtin.py:83-96`）。
</details>

**E3.** `(B, C, T)` 上的 `x.cumsum(dim=1)` 與 `x.cumsum(dim=-1)` 都被接受，`x.cumprod(dim=-1)` 則不被接受。決定在哪裡做？被接受的兩個各是什麼 `Kind`？

<details><summary>參考解答</summary>

`cumsum` 有自己的 handler `_cumsum`（`registry/handlers/pointwise.py`）；`cumprod` 仍在 `_REDUCE_FNS` / `_REDUCE_METHODS` 裡、dim 位置為 1，handler 是 `_dim_op(1)`。`_cumsum` 把 `dim` 正規化後和時間軸比較：`norm_dim(1, 3) = 1 ≠ t = 2` → 交給 `elementwise_spec` → `POINTWISE`；`norm_dim(-1, 3) = 2 == t` → 沿時間的累加，即 `Kind.SCAN`。這種累加是因果的，只要一個 accumulator frame 就能串流。`cumprod` 沿時間走 `_dim_op(1)`，被拒絕：「operates along the time axis」。

```python
show(last(lambda x: x.cumsum(dim=1), x))
show(last(lambda x: x.cumsum(dim=-1), x))
attempt("x.cumprod(dim=-1)", lambda x: x.cumprod(dim=-1), x)
```

```
pointwise time_dim=2 out_time_dim=2 extra={'time_inputs': [('x', 2)]}
scan time_dim=2 out_time_dim=2
x.cumprod(dim=-1)            -> UnsupportedOpError: node 'cumprod': operates along the time axis (not streamable)
```
</details>

**E4.** 預測 `(B, C, T)` 上 `x[:, :, None, 5:]` 的 spec（`None` 會插入一維），然後驗證。

<details><summary>參考解答</summary>

`_getitem` 數輸入維時跳過 `None`（`registry/handlers/shape.py:70-71`）：各項對應到輸入維 `0, 1, (新的一維), 2`，所以時間那一項是 `5:` → `CROP_HEAD`、`crop=5`；`rest_index` 是把時間項換成 `:` 之後的 `(:, :, None, :)`；`time_dim` 是 2，`out_time_dim` 來自 shape run：輸出是 `(B, C, 1, T − 5)`，所以是 3。

```python
show(last(lambda x: x[:, :, None, 5:], x))
```

```
crop_head time_dim=2 out_time_dim=3 crop=5 extra={'rest_index': (slice(None, None, None), slice(None, None, None), None, slice(None, None, None))}
```
</details>

## 下一章

[第 10 章 — 分析 pass 1：`S`、`a`、`b` 與最小 hop](ch10_analysis_rf_pass_zh.md)：本章的 spec 接下來由 `_pass_rf` 消費，每種 `Kind` 一條 receptive-field 規則。
