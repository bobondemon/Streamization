# 第 9 章 — Op registry：每個 op 的 handler

[← 回大綱](table_of_content_zh.md) · English: [ch09_registry_op_handlers.md](ch09_registry_op_handlers.md) · 下一章：[第 10 章 — 分析 pass 1](ch10_analysis_rf_pass_zh.md)

## 目標

* 了解 handler 的契約：`NodeCtx → TemporalSpec`，否則丟出 `UnsupportedOpError`。
* 讀完 `registry.py` 的每個 handler 家族：elementwise、layout、window（conv / pool / pad）、transposed conv、
  upsample、RNN、`getitem` / `getattr` / `size`、帶 `dim` 的 op、禁止表。
* 知道 `extract` 如何分派（dispatch），以及 `register_pointwise` / `register_handler` 如何擴充 library。

先備知識：[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`TemporalSpec` 欄位）、[第 8 章](ch08_axis_tracking_zh.md)
（`ShapeRuns`、handler 何時被呼叫）。

## 1. 觀念

### 1.1 handler 決定什麼

`classify_graph`（第 8 章）已經知道每個 node 在 `L`、`2L`、`B+1` 的 shape 與輸出的時間維。它不知道的是
「這個 op 如何沿時間搬動資訊」。這就是 handler 的工作（`registry.py:1-4`）：給一個 `NodeCtx`（node、已分類的輸入、
shape run），回傳一個 `TemporalSpec`——`Kind` 加上分析需要的數字（`k_eff, s, pl, pr, f, p, op, crop, …`）——
或丟出附理由的 `UnsupportedOpError`。

整個檔案貫穿兩條設計原則：

* **預設拒絕。** 未知的 module / function / method 一律是錯誤，即使看起來無害（`registry.py:951-952`：「leaf module
  with no parameters and identical in/out shape is NOT assumed pointwise」）。使用者用 `register_pointwise` 主動加入。
* **時間軸必須保持可分離。** 每個 handler 都檢查這個 op 不會混合幀：reduction、softmax、`cat`、`Linear`、`matmul`、
  `LayerNorm`、`GLU` 只有在 `dim` 「不是」時間軸時才接受；slice 必須讓時間軸維持單純的 `[c:]` 或 `[:-c]`。

### 1.2 三張表

handler 依 node 的 op 查表（`extract`，`:936-964`）：`call_module` → `MODULE_TABLE`（一串依序搜尋的 `(type, handler)`，
所以子類別也能命中：`nn.RNNBase` 涵蓋 `RNN/GRU/LSTM`）、`call_function` → `FUNCTION_TABLE[target]`、`call_method` →
`METHOD_TABLE[name]`。`placeholder`、`get_attr`、`output` 內建處理。表在 import 時建立一次（`:837-907`），來源是
unary / binary / layout / reduce / forbidden 的清單（`:750-835`）。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| handler 的 context | `registry.py:27-101` `NodeCtx` | `in_time`、`in_shape`、`time_args`、`out_time_dim`、`arg` |
| 輔助函式 | `:109-206` `_ntuple`、`_norm_dim`、`_single_time_input`、`_const`、`_forbidden`、`_spatial_index`、`_bind` | |
| elementwise | `:142-170` `_elementwise` | `POINTWISE` vs `SYNC`；對齊檢查 |
| layout / view | `:173-180` `_layout`、`:616-619` `_view` | `rewrite_time_size` |
| window op | `:214-219` `_window_spec`、`:222-247` `_conv_module`、`:253-282` `_conv_fn`、`:285-338` pool、`:341-373` pad | |
| transposed conv | `:381-420` `_convt_spec`、`_convt_module`、`_convt_fn` | 拒絕 `output_size` |
| upsample | `:423-455` `_upsample_spec`、`_upsample_module`、`_interpolate_fn` | 只有 nearest、整數倍 |
| RNN | `:463-488` `_rnn_module` | `extra["outputs"]`、`h0` |
| 索引 / shape 整數 | `:496-580` `_getitem`、`:583-593` `_getattr`、`:596-605` `_size`、`:608-613` `_int_arith` | |
| 帶 `dim` 的 op | `:627-651` `_dim_op`、`:654-661` `_linear`、`:664-685` `_matmul`、`:688-735` norm / softmax / GLU | |
| 表 | `:750-835` 清單、`:837-907` 建表 | |
| 擴充 API | `:910-926` `register_pointwise`、`register_handler` | |
| 分派 | `:929-964` `_lookup_module`、`extract` | |

### 2.1 `NodeCtx`

```python
# streamization/registry.py:54-61
def in_time(self, arg) -> Optional[int]:
    """Time dim of an input node's output (None if it carries no time axis)."""
    info = self.info(arg)
    if info is None or info.spec is None:
        return None
    if info.spec.extra.get("outputs") is not None:
        raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
    return info.spec.out_time_dim
```

`in_time(a)` 是每個 handler 第一個問的問題：「這個輸入帶時間嗎？在哪一維？」`in_shape(a, run)` 從輸入儲存的
`ShapeRuns` 取 shape（`:63-67`），`time_args()` 列出帶時間軸的輸入（`:73-80`），`out_time_dim` / `out_shape` /
`out_rank` 描述 node 自己的結果（`:83-94`），`arg(i, name, default)` 讀「位置或關鍵字」引數（`:96-101`）。
`ctx.module` 解析 `call_module` 的 target（`:41-43`），`ctx.err(reason)` 建立例外（`:45-46`）。

### 2.2 輔助函式

* `_ntuple(v, n)`（`:109-114`）——把 `2` 或 `(2,)` 展開成 `(2, 2)` 給 2-D op 用。
* `_norm_dim(d, rank)`（`:117-118`）——負的 dim → 正的。
* `_single_time_input(ctx)`（`:125-133`）——唯一帶時間軸的輸入；單輸入 op 卻有兩個時就報錯。
* `_const(ctx, **extra)`（`:136-139`）——一個 `CONST` spec；多數 handler 開頭都是「沒有時間輸入 → `_const`」。
* `_forbidden(reason)`（`:183-188`）——「只有」在存在帶時間軸輸入時才報錯的 handler。
* `_spatial_index(ctx, t, rank, nd)`（`:191-195`）——`kernel_index`：時間軸在最後 `nd` 個空間維中的位置
  （`t − (rank − nd)`）；若時間是 conv 的 batch 或 channel 維就報錯。
* `_bind(ctx, names, defaults, skip)`（`:198-206`）——把 functional 呼叫的位置 / 關鍵字引數
  （`F.conv1d(x, w, b, stride, padding, …)`）綁到名字上。

### 2.3 `_elementwise`：pointwise 或 sync

```python
# streamization/registry.py:151-167
# every time-bearing input must sit at the same right-aligned position
for a, t in ta:
    r = _tensor_rank(ctx.in_shape(a))
    if check_align and r - t != out_rank - out_t:
        raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
# non-time tensor inputs must broadcast (size 1 / absent) along time
for a in (...):
    if ctx.in_time(a) is None:
        shp = ctx.in_shape(a); r = _tensor_rank(shp)
        ...
        pos = r - (out_rank - out_t)
        if pos >= 0 and shp[pos] != 1:
            raise UnsupportedOpError(ctx.name, f"input '{a.name}' has no time axis but varies along it (size {shp[pos]})")
names = {a.name for a, _ in ta}
kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
```

Broadcasting 是靠右對齊的，所以「同一個時間軸」指的是「離最後一維同樣的距離」（`r − t`）。常數 `(1, C, 1)` 的 bias
沿時間 broadcast（時間位置 size 1）沒問題；位置表 `(1, 1, T)` 會依絕對幀索引作用，被拒絕。一個時間輸入 →
`POINTWISE`；兩個以上不同的時間輸入 → `SYNC`（第 4、11 章）。`extra["time_inputs"]` 記錄它們。

### 2.4 Layout 與 view

`_layout`（`:173-180`）接受單一時間輸入，輸出時間維取自 shape run——op 可以把軸搬到任何地方，只要它還活著。
`_view`（`:616-619`）是 `_layout` 加上 `extra["rewrite_time_size"] = True`：`x.view(B, C, 64)` 把範例的長度寫死了，
builder 會把那一項換成 `x.size(t)`（`builder.py:308-320`）。

### 2.5 Window op

```python
# streamization/registry.py:214-219
def _window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, compute) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, compute=compute)
```

`k_eff = d(k−1)+1` 是 Distill 的 dilated kernel（第 3 章）。每個 window handler 最後都走到這裡；差別在數字從哪來：

* `_conv_module(nd)`（`:222-247`）：從 module 讀 `kernel_size[ki]`、`stride[ki]`、`dilation[ki]`、`padding[ki]`。
  `padding_mode != "zeros"` 被拒絕（`:230-231`，reflect / replicate / circular 需要 chunk 另一端的幀）。
  `padding="same"` 依 PyTorch 的方式拆分：`total = d(k−1)`，`pl = total // 2`，`pr = total − pl`（`:241-242`）——
  偶數 `k` 時不對稱——且 stride ≠ 1 時拒絕（`:239-240`）。
* `_conv_fn(nd)`（`:253-282`）：相同，但數字來自對 `["input", "weight", "bias", "stride", "padding", "dilation", "groups"]`
  做 `_bind`；kernel 從權重的 shape 讀（`wshape[2 + ki]`），所以權重必須是 graph node（`get_attr`）。
* `_pool_params`（`:285-294`）：`stride=None` 表示 `stride=kernel`；`ceil_mode=True` 被拒絕（最後一個視窗會依賴總長度），
  `AvgPool(count_include_pad=False)` 且有時間 padding 也被拒絕（邊緣視窗的除數會依賴位置）。`_pool_module` /
  `_pool_fn` 對 max pooling 設 `pad_value = -inf`（`:310`、`:335`）——FIFO 的初始內容必須是 `max` 的單位元素。
* `_pad_spec`（`:341-355`）：`F.pad` 從「最後一維」往前列 pad，`(left_last, right_last, left_second_last, …)`，
  所以令 `e = rank − 1 − t`，時間的那一對就是 `pad[2e], pad[2e+1]`（`:343-346`）。動態的量、沿時間的非 constant
  mode、負的（裁切）pad 都被拒絕；結果是 `k = s = 1`、以 pad 值當 `pad_value` 的 `WINDOW`。

### 2.6 Transposed conv 與 upsample

`_convt_spec`（`:381-386`）存 `k_eff, s, p, op`（第 5 章）；`_convt_module` 拒絕明確的 `output_size` 引數
（`:395-396`，它會讓長度依賴呼叫端）。`_upsample_spec`（`:423-435`）只接受 `mode in ("nearest", "nearest-exact")`、
沿時間為整數的 `scale_factor`、且沒有明確 `size`——線性插值需要分數的 receptive field（README roadmap）。

### 2.7 RNN

```python
# streamization/registry.py:468-487
if m.bidirectional:
    raise ctx.err("bidirectional RNN is not streamable")
...
expected_t = (1 if m.batch_first else 0) if rank == 3 else 0
if t != expected_t:
    raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={m.batch_first}), got {t}")
h0 = ctx.arg(1, "hx", None)
...   # h0 的每個 leaf 必須是 get_attr Node，否則 "RNN initial state must be None or a constant attribute"
spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=m.batch_first, out_time_dim=t,
                    compute={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
spec.extra["final_state_outputs"] = True
spec.extra["h0"] = h0_attr
```

RNN node 的值是 tuple `(y, h)`（或 `(y, (h, c))`），所以 spec 在 `extra["outputs"]` 帶一棵時間維的「樹」；
`_getitem`（§2.8）把 `rnn[0]` 變成 `LAYOUT`、`rnn[1]` 變成標記 `final_state` 的 `CONST`。`in_time` 拒絕 tuple 的
其他任何消費者（`:59-60`）。

### 2.8 `getitem`、`getattr`、`size`、整數算術

`_getitem`（`:496-580`）有三個分支：

1. **tuple 輸出**（`:503-516`）：對 `extra["outputs"]` 做整數索引 → `LAYOUT`（時間維 `sel`），或帶 `final_state` 的
   `CONST`，或 LSTM `(h, c)` 對應的巢狀 `CONST`（帶 `outputs`）。
2. **shape tuple**（`:518-523`）：`x.shape[i]` → 一個 `CONST` 整數，當且僅當 `i` 是時間項時 `dyn_time=True`
   （`shape_of`、`rank` 來自 `_getattr`，`:587-590`）。
3. **tensor 索引**（`:525-580`）：展開 `Ellipsis`，找出落在時間軸上的那一項（`:544-553`），其餘項記進 `rest_index`
   （`:554-557`）；然後：

```python
# streamization/registry.py:558-580（濃縮）
if isinstance(time_item, int):      raise ctx.err("integer indexing on the time axis removes it")
if step not in (None, 1):           raise ctx.err("strided slicing on the time axis is not supported")
if st in (None, 0) and sp is None:  return TemporalSpec(Kind.LAYOUT, ...)                       # x[:, 0], x[:, :2]
if st is not None and st != 0 and sp is None:
    if st < 0:                      raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_HEAD, ..., crop=st, extra={"rest_index": rest_index})
if st in (None, 0) and sp is not None:
    if sp >= 0:                     raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
    return TemporalSpec(Kind.CROP_TAIL, ..., crop=-sp, extra={"rest_index": rest_index})
raise ctx.err("slicing the time axis with both start and stop is not supported")
```

Node 值的邊界（`x[..., :x.size(-1)//2]`）與 boolean / tensor 索引更早就被拒絕（`:530-534`、`:563-564`）。
`_getattr`（`:583-593`）把 `.T/.mT` 交給 `_layout`、`.shape` 變成 `shape_of` 常數、`.dtype/.device/.ndim` 變成
普通常數。`_size`（`:596-605`）是 method 版：`x.size()` → `shape_of`，`x.size(d)` → `dyn_time = (d 是時間)`。
`_int_arith`（`:608-613`）讓 `operator.add` 等同時能作用在 tensor（→ `_elementwise`）與整數上（→ `CONST`，
傳遞 `dyn_time`）。

### 2.9 帶 `dim` 的 op

`_dim_op(dim_pos, allow_none, dim_name, is_cat)`（`:627-651`）是 reduction、softmax、`cumsum`、`flip`、`cat`、
`stack` 的工廠：讀 `dim` 引數，`None` 時拒絕（「reduction over all dims」）除非 `allow_none`，任一 dim 等於時間軸時
拒絕（「operates along the time axis」），否則交給 `_elementwise`（只有 `cat`/`stack` 做對齊檢查，它們的輸入必須
對齊）。`_linear`（`:654-661`）拒絕 `t == rank − 1`（沿時間的 Linear），否則 pointwise；`_matmul`（`:664-685`）
只允許時間當兩個運算元的 batch 維（絕不能是被縮併或矩陣的維）；`_batchnorm`（`:688-691`）拒絕 training 模式；
`_layernorm_*`（`:694-714`）拒絕 `normalized_shape` 涵蓋時間；`_softmax_module` 與 `_glu_module`（`:717-735`）
拒絕 `dim == time`。

### 2.10 表、分派、擴充

```python
# streamization/registry.py:947-953
if n.op == "call_module":
    m = ctx.module
    h = _lookup_module(m)
    if h is None:
        # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
        raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
    return h(ctx)
```

`register_pointwise(target)`（`:910-917`）為 method 名稱、module 型別（插在 `MODULE_TABLE` 的「最前面」，所以會
勝過 `_FORBIDDEN_MODULES`）或 function 登記 `_elementwise`；`register_handler(target, handler)`（`:920-926`）
同樣方式登記你自己的 handler——這是第 18 章「新增一個 op」練習的掛鉤。import 之後三張表分別有 186 個 function、
143 個 method、49 個 module 項目。

## 3. 手算範例：用 `tests/helpers.py` 印 spec

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "tests")
import torch, torch.nn as nn, torch.fx as fx
from helpers import classify, spec_of
def show(s):
    print(f"kind={s.kind.value} time_dim={s.time_dim} out_time_dim={s.out_time_dim} k_eff={s.k_eff} s={s.s} pl={s.pl} pr={s.pr} "
          f"pad_value={s.pad_value} kernel_index={s.kernel_index} crop={s.crop} extra={ {k: v for k, v in s.extra.items() if k != 'runs'} }")
```

`Seq` 是測試裡的 `nn.Sequential` 包裝（node 名稱 `body_0`、`body_1`……）。

```python
_, infos = classify(Seq(nn.Conv1d(2, 2, 3, dilation=2, padding=2)), torch.randn(1, 2, 20)); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.Conv1d(1, 1, 4, padding="same")), torch.randn(1, 1, 30));       show(spec_of(infos, "body_0"))
_, infos = classify(Seq(nn.MaxPool1d(3, stride=2, padding=1)), torch.randn(1, 2, 30));      show(spec_of(infos, "body_0"))
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=5 s=1 pl=2 pr=2 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 3, 'd': 2}
kind=window time_dim=2 out_time_dim=2 k_eff=4 s=1 pl=1 pr=2 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 4, 'd': 1}
kind=window time_dim=2 out_time_dim=2 k_eff=3 s=2 pl=1 pr=1 pad_value=-inf kernel_index=0 crop=0 extra={'k': 3, 'd': 1}
```

`k=3, d=2` 得到 `k_eff = 2·2+1 = 5`（原始 `k`、`d` 留在 `extra`）；`k=4` 的 `padding="same"` 把 `total = 3` 拆成
`1 | 2`；max pooling 得到 `pad_value=-inf`。

同一個 `Conv2d`，時間先在 `H`、再在 `W`：

```python
m = nn.Conv2d(1, 2, (3, 5), stride=(1, 2), padding=(1, 2))
_, infos = classify(Seq(m), torch.randn(1, 1, 20, 16), time_dim=2); show(spec_of(infos, "body_0"))
_, infos = classify(Seq(m), torch.randn(1, 1, 16, 20), time_dim=3); show(spec_of(infos, "body_0"))
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=3 s=1 pl=1 pr=1 pad_value=0.0 kernel_index=0 crop=0 extra={'k': 3, 'd': 1}
kind=window time_dim=3 out_time_dim=3 k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 kernel_index=1 crop=0 extra={'k': 5, 'd': 1}
```

`kernel_index` 從 `(kernel, stride, padding)` 中挑出 `H` 的項 `(3, 1, 1)` 或 `W` 的項 `(5, 2, 2)`。

3-D 與 4-D tensor 上的 `F.pad`（`e = rank − 1 − t`）：

```python
F.pad(x, (2, 0), value=1.5)   # (B, C, T)：    e = 0 -> pl, pr = pad[0], pad[1]
F.pad(x, (0, 0, 3, 1))        # (B, C, T, F)，time_dim=2：e = 1 -> pl, pr = pad[2], pad[3]
```

```
kind=window time_dim=2 out_time_dim=2 k_eff=1 s=1 pl=2 pr=0 pad_value=1.5 kernel_index=None crop=0 extra={'k': 1, 'd': 1}
kind=window time_dim=2 out_time_dim=2 k_eff=1 s=1 pl=3 pr=1 pad_value=0.0 kernel_index=None crop=0 extra={'k': 1, 'd': 1}
```

切片——`x[..., 2:]`、`x[:, :1, 1:]`、`x[:, :, :-3]`、`x[:, 0]`：

```
kind=crop_head time_dim=2 out_time_dim=2 ... crop=2 extra={'rest_index': None}
kind=crop_head time_dim=2 out_time_dim=2 ... crop=1 extra={'rest_index': (slice(None, None, None), slice(None, 1, None), slice(None, None, None))}
kind=crop_tail time_dim=2 out_time_dim=2 ... crop=3 extra={'rest_index': None}
kind=layout    time_dim=2 out_time_dim=1 ... crop=0 extra={}
```

`x[:, :1, 1:]` 的時間項 `1:` 變成 `crop=1`，其餘 `(:, :1, :)` 留在 `rest_index`，builder 在 delay FIFO 之後再套用
（`builder.py:571`）。`x[:, 0]` 完全沒碰時間：它是時間軸從 2 移到 1 的 `LAYOUT`。

Elementwise——residual 的 `c(x) + x`、`(1, C, 1)` 的 bias、`(1, 1, T)` 的位置表：

```
kind=sync      time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('c', 2), ('x', 2)]}
kind=pointwise time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('x', 2)]}
AxisTrackingError node 'add': fails when the sequence length changes (RuntimeError: The size of tensor a (40) must match the size of tensor b (20) at non-singleton dimension 2)
```

（位置表在第 8 章的 `2L` run 就被抓了；`_elementwise` 在 `:164-165` 的 size-1 檢查是給「剛好能 broadcast」的表
當後盾。）

一個 GRU、一個 transposed conv、一個 upsample，以及 `shape`/`view` 鏈：

```
kind=rnn time_dim=1 out_time_dim=1 ... extra={'outputs': [1, None], 'final_state_outputs': True, 'h0': None}
kind=convt k_eff=4 s=2 p=1 op=1
kind=upsample f=3
x          op=placeholder   target=x                      kind=pointwise extra={'placeholder': True}
getattr_1  op=call_function target=<built-in function getattr> kind=const     extra={'shape_of': 2, 'rank': 3}
getitem    op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': False}
getitem_1  op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': False}
getitem_2  op=call_function target=<built-in function getitem> kind=const     extra={'dyn_time': True}
view       op=call_method   target=view                   kind=layout    extra={'rewrite_time_size': True}
```

`B, C, T = x.shape` 對 `shape_of` 常數產生三個 `getitem`；只有第三個（索引 2 = 時間）是 `dyn_time`，而 `view`
可以消費它。

對未知的 leaf module 使用 `register_pointwise`（`tests/test_registry.py:122-147`）：

```python
class Weird(nn.Module):
    def forward(self, x): return x * 2
class Tr(fx.Tracer):
    def is_leaf_module(self, m, q): return isinstance(m, Weird)      # 讓 Weird 留成 call_module
gm = fx.GraphModule(M(), Tr().trace(M()))                            # M 裡有 self.w = Weird()
classify_graph(gm, torch.randn(1, 2, 10))                            # -> 錯誤
register_pointwise(Weird)
classify_graph(gm, torch.randn(1, 2, 10))["w"].spec                  # -> pointwise
```

```
UnsupportedOpError node 'w': unknown module type Weird; use register_pointwise() if it is pointwise along time
MODULE_TABLE[0] = (<class '__main__.Weird'>, <function _elementwise at 0x...>)
kind=pointwise time_dim=2 out_time_dim=2 ... extra={'time_inputs': [('x', 2)]}
```

以及一批拒絕範例，每個都點名 node：

```
x[..., ::2]                        -> UnsupportedOpError: node 'getitem': strided slicing on the time axis is not supported
x[..., :5]                         -> UnsupportedOpError: node 'getitem': x[..., :c] (fixed-length prefix of the time axis) is not streamable
x[..., -5:]                        -> UnsupportedOpError: node 'getitem': x[..., -c:] (suffix of the time axis) is not streamable
x[..., 2:8]                        -> UnsupportedOpError: node 'getitem': slicing the time axis with both start and stop is not supported
x[..., 0]                          -> UnsupportedOpError: node 'getitem': integer indexing on the time axis removes it
torch.cat([x, x], -1)              -> UnsupportedOpError: node 'cat': operates along the time axis (not streamable)
torch.softmax(x, -1)               -> UnsupportedOpError: node 'softmax': operates along the time axis (not streamable)
x.mean()                           -> UnsupportedOpError: node 'mean': reduction over all dims (including time) is not streamable
x @ x.transpose(1, 2)              -> UnsupportedOpError: node 'matmul': matmul mixes the time axis of both operands
torch.cummax(x, 1)[0]              -> UnsupportedOpError: node 'cummax': unknown function cummax; use register_pointwise() if it is pointwise along time
F.pad(x, (1, 1), mode='reflect')   -> UnsupportedOpError: node 'pad': pad mode 'reflect' along the time axis is not streamable
```

## 4. 練習

**E1.** `nn.Conv1d(1, 1, 4, padding="same")` 得到 `(pl, pr) = (1, 2)`。offline 輸出幀 `j` 讀哪些輸入幀？為什麼 handler
拒絕 `padding="same"` 搭配 `stride=2`？

<details><summary>參考解答</summary>

`pl = 1` 時，輸出 `j` 讀輸入 `[j − 1, j + 2]`（`a = −1, b = 2`，第 3 章）。PyTorch 的 `"same"` 把多出來的 pad 放右邊
（`total − total//2`），handler 在 `registry.py:241-242` 重現了這點。`stride > 1` 時 PyTorch 自己就會報錯
（`padding='same' is not supported for strided convolutions`），所以 handler 在 `:239-240` 先行拒絕，而不是留給
`_check` 之後失敗。
</details>

**E2.** 對 `(B, C, T, F)` tensor、`time_dim=1`（時間在 channel 軸！）做 `F.pad(x, (1, 2, 3, 4))`。`_pad_spec` 回傳什麼？

<details><summary>參考解答</summary>

`e = rank − 1 − t = 4 − 1 − 1 = 2`，而 `2e + 1 = 5 ≥ len(pad) = 4`，所以時間軸完全沒被 pad：`pl = pr = 0`
（`registry.py:344-346`），一個 `k = s = 1` 的 `WINDOW`——沿時間是 no-op，padding 只碰 `F` 與 `T` 的鄰居。
（它是 `WINDOW` 而不是 `POINTWISE`，因為 builder 仍要把時間項歸零後重新發出這個 pad。）
</details>

**E3.** `(B, C, T)` 上的 `x.cumsum(dim=1)` 被接受，`x.cumsum(dim=-1)` 不被接受。決定在哪裡做？被接受的那個是什麼 `Kind`？

<details><summary>參考解答</summary>

`"cumsum"` 在 `_REDUCE_METHODS` 裡、dim 位置 1（`registry.py:795`），所以 handler 是 `_dim_op(1)`。
`_norm_dim(1, 3) = 1 ≠ t = 2` → 交給 `_elementwise` → `POINTWISE`（一個時間輸入）。`dim=-1` 時
`_norm_dim(-1, 3) = 2 == t` → 「operates along the time axis (not streamable)」（`:648-649`）。
</details>

**E4.** 預測 `(B, C, T)` 上 `x[:, :, None, 5:]` 的 spec（`None` 會插入一維），然後驗證。

<details><summary>參考解答</summary>

`_getitem` 數輸入維時跳過 `None`（`registry.py:548-549`）：各項對應到輸入維 `0, 1, (新), 2`，所以時間項是 `5:` →
`CROP_HEAD`、`crop=5`；`rest_index = (slice(None), slice(None), None, slice(None))`；`out_time_dim` 是 3（來自
shape run：`(B, C, 1, T−5)`），`time_dim` 是 2。
</details>

## 下一章

[第 10 章 — 分析 pass 1：`S`、`a`、`b` 與最小 hop](ch10_analysis_rf_pass_zh.md)：本章的 spec 接下來由 `_pass_rf`
消費，每種 `Kind` 一條 receptive-field 規則。
