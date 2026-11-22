# 第 13 章 — Builder II：RNN、transposed conv、upsample、crop

[← 回大綱](table_of_content_zh.md) · English: [ch13_builder_rnn_convt_upsample_crop.md](ch13_builder_rnn_convt_upsample_crop.md) · 下一章：[第 14 章 — Runner 與 report](ch14_runner_and_report_zh.md)

## 目標

* 讀懂 `emit_rnn`：`pad_to_≥1` 技巧、空 chunk 的 gate `h' = h + (h1 − h)·(n > 0)`，以及原始的 `getitem` node 如何拆開 `(y, h)` tuple。
* 逐步讀懂 `emit_convt` — overlap-add（重疊相加）進 `tail`、`drop` 計數器、`hold` 緩衝、flush 路徑 — 並理解*為什麼* bias 最後才加、*為什麼* drop state 是只有長度的 `int8` tensor。
* 讀懂 `emit_upsample`、`emit_crop_head` / `emit_crop_tail` 與 `_rest_index`。
* 走一遍 `convt_basic` 產生的程式碼、逐次呼叫追蹤大 padding transposed conv 的 state，並觀察 GRU 的 hidden state 不被空 chunk 改動。

先備知識：[第 5 章](ch05_fractional_rates_and_min_hop_zh.md) §1.2（transposed conv 為什麼需要 `tail / drop / hold`，以及 `tau`、`D`、`h`）、[第 11 章](ch11_analysis_counts_and_states_zh.md)（每種 state 的幀數與 shape）與 [第 12 章](ch12_builder_window_and_sync_zh.md)（builder 的基礎機制、recipe 與 `EmitCtx`，§1.7）。

## 1. 觀念

### 1.1 為什麼三個 emitter 都以 `pad_to_≥1` 開頭

`nn.GRU`、`ConvTranspose1d`、`nn.Upsample` 都拒絕長度為 0 的時間軸（`Expected sequence length to be larger than 0 in RNN`、`Only zero batch or zero channel inputs are supported`、`Input and output sizes should be greater than 0`）。但空 chunk 是合法的 — 測試套件刻意會餵，而 RNN 前面的 valid conv 在前幾次呼叫會送 0 幀給它（`model_zoo/rnn.py:94-107`）。所以 `emit_rnn`、`emit_convt`、`emit_upsample` 都先算 `nfr = size(x, t)`，把 kernel 套在 `x1 = pad(x, right = max(0, 1 − nfr))` 上 — chunk 為空時多一個全零的假幀 — 然後確保這個假幀沒有任何影響：輸出 narrow 到 `nfr` 幀（或 `nfr·s`、`nfr·f`），攜帶的 state 則用 gate 保護。

### 1.2 `emit_rnn`：空 chunk 的 gate

`emit_rnn`（`builder.py:326-368`）：

```
nfr  = size(x, t)
x1   = pad_to_≥1(x)
out  = rnn(x1, h_in)               # h_in 是 h state（GRU/RNN）或 (h, c) tuple（LSTM）
y, h1 = out[0], out[1]
gate = nfr > 0
y_out = narrow(y, t, 0, nfr)
h'   = h_in + (h1 − h_in) · gate   # select(new, old)
env[n] = (y_out, h')
```

RNN 是這四個 emitter 裡**唯一沒有 recipe 的**（第 9 章 §2.11）。原因就寫在上面這段：`h_in` 要從 state 組出來、`h'` 要寫回 state、`env[n]` 存的是一個 tuple 而不是單一 node。recipe 的契約是「備妥的輸入 → 一個輸出 node」，這些都裝不進去，所以 `emit_rnn` 整段留在 builder 裡。

遇到空 chunk 時，GRU 跑在一個零幀上、產生某個 `h1 ≠ h_in`；gate 是 `False`，所以 `(h1 − h_in)·False = 0`，state 原封不動回傳。`tests/test_rnn.py:35-56` 驗證的正是這件事：四次 1 幀的呼叫進 `k = 5` 的 valid conv，GRU 什麼都收不到，hidden state 保持全零（`wrappers.py:43`）。用算術而不是 `torch.where` 來寫這個選擇，讓它維持是純 elementwise op 配一個 Python bool，可以 trace、在任何裝置上跑，也不需要 mask tensor。

`env[n]` 是一個 **tuple** `(y_out, h')`。原始 graph 透過 `getitem` node 讀 RNN（`y, _ = self.gru(...)`）；`_emit` 在建圖時就把對 tuple 值的 `getitem` 解掉（`builder.py:168-170`）而不發出 node，所以那些原始 `getitem` 在 streaming graph 中消失。LSTM 的 `h_in` 是兩個 state placeholder 的 pair，`h1` 用兩個 builder 發出的 `getitem` 拆開，`select` 各套一次（`builder.py:359-364`）。

### 1.3 `emit_convt`：帶 tail、drop、hold 的 overlap-add

本節建構的是 overlap-add 形式；另一種 sub-pixel 算法見第 5 章 §1.2（「兩種算法」）。量化的 transposed conv 預設以 sub-pixel 形式串流，它不需要專屬的 emitter — 就是一個一般 conv、一次交錯（UPSAMPLE，§1.4）與兩個裁切（§1.5）。

`emit_convt`（`builder.py:410-463`）就是第 11 章 §1.4 的圖畫成 graph。令 `n = nfr`，`tau, D, h` 來自 `_convt_consts`：

```
x1   = pad_to_≥1(x)
full = convT_nobias(x1)                            # StreamConvT / FnConvT：bias None，時間軸 padding 與 output_padding 歸零
Lf   = max(0, (n − 1)·s + k_eff)                   # n 幀貢獻的真實長度
full = narrow(full, 0, Lf) · (n > 0)               # 假幀不貢獻任何東西
ext  = pad(tail, right = n·s)                      # tau + n·s 幀：舊 tail，之後是零
acc  = cat(ext[:Lf] + full, ext[Lf:])              # overlap-add
forward: 吐出 e1 = acc[:n·s]，tail' = acc[n·s : n·s + tau]
flush:   吐出 e1 = pad(acc, right = op) — 全部，再加 output padding；tail' = 空
drop : d = min(len(drop), len(e1)); e2 = e1[d:]; drop' = drop[:len(drop) − d]
hold : buf = cat(hold, e2); keep = h（forward）或 D（flush）
       y = buf[: max(0, len(buf) − keep)]; hold' = 其餘
out  = AddBias(y)                                 # bias 在這裡加、只加一次
```

兩個設計決定值得說明*為什麼*：

`full = convT_nobias(x1)` 這一行就是 CONVT 的 recipe（`convt_module` 或 `convt_fn`，第 9 章 §2.11）。它和 WINDOW 的 recipe 有一點不同：**回傳的不只是一個 node**，而是一個 `ConvtOut` —— 算好的 `full`、加 bias 用的 module，以及它需要的引數。下一段說明為什麼要拆開。

* **Bias 在 overlap-add 之後加。** `ConvTranspose` 每個輸出幀只加一次 bias。重疊區裡兩段貢獻相加；若每段都帶 bias，重疊的幀會加到兩次。幀也會跨呼叫留在 `tail` 裡，bias 得先減再加。所以 `StreamConvT`（`wrappers.py:79-91`）用 `bias=None` 呼叫 `F.conv_transpose*d`，tail 不含 bias，`AddBias`（`wrappers.py:108-120`）在吐出的幀上恰好加一次 `b.view(1, C, 1, …)`。`tests/test_convtranspose.py:26-33` 把每個 bias 設成 3.0 來抓重複相加。
* **Drop 是只有長度的 `int8` tensor。** Graph 是純函數：每一份 state 都必須是「送出去、再收回來」的 tensor。「還剩幾幀要丟」唯一需要的資訊是一個整數，所以它被存成 shape `(T,)`、dtype `int8` 的 tensor 的*長度* — `size(drop, 0)` 讀它、`narrow(drop, 0, 0, L − d)` 遞減它，每個待丟的幀花 1 byte（steady state 時是 0，第 11 章 §3.2）。`emit_crop_head` 用同樣的手法。

### 1.4 `emit_upsample`

`emit_upsample`（`builder.py:466-475`）：`x1 = pad_to_≥1(x)`，交給 UPSAMPLE 的 recipe，再沿輸出的時間軸 `narrow(y, t_out, 0, nfr·f)`。recipe 有兩個：`upsample_module` 原樣沿用原本的 `nn.Upsample` module，`interpolate_fn` 則把 `x1` 代入原本的 functional 呼叫（第 9 章 §2.11）。整數倍的 nearest upsampling 以「輸入幀」為單位是 pointwise 的，所以沒有 state — 只有第 5 章的分數 `S = S_in / f`。第三個 recipe `interleave` 服務把時間與內側維度合併的 reshape（第 9 章 §2.4，transposed conv 的 sub-pixel 形式）：重發 reshape 時把時間項設為 `len(x1) · f`。它輸出的時間軸位置可能和輸入不同，所以 narrow 用的是 `t_out`。

### 1.5 `emit_crop_head` / `emit_crop_tail`

* `emit_crop_head`（`builder.py:478-489`）：和 convT 一模一樣的 `drop` 計數器 — `d = min(len(drop), len(x))`，吐出 `x[d:]`，計數器縮短。
* `emit_crop_tail`（`builder.py:497-508`）：`hold` 緩衝 — `buf = cat(hold, x)`，吐出 `buf[: max(0, len − crop)]`，留最後 `crop` 幀。forward graph 永遠不釋放；flush graph 完全相同，所以最後 `crop` 幀留在殘餘 state 裡 — 它們正是 `x[..., :-c]` 丟掉的幀。
* `_rest_index`（`builder.py:491-495`）：registry 把 `getitem` 的非時間部分（例如 `y[:, :1, 1:]`）存進 `spec.extra["rest_index"]`（`registry/handlers/shape.py:79`）；時間軸 narrow 之後 builder 用一個 `operator.getitem` node 補回去。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| RNN emitter | `streamization/builder.py:326-368` `emit_rnn` | `gate` 在 `builder.py:351`、`select` 在 `builder.py:353-356`、tuple `env` 在 `builder.py:364, 368` |
| tuple `getitem` 解析 | `wrappers.py:31-32` | 在 `_emit` 裡 |
| convT emitter | `builder.py:410-463` `emit_convt` | `Lf` 在 `builder.py:421`、overlap-add `builder.py:426-429`、forward/flush `builder.py:430-435`、drop `builder.py:437-443`、hold `builder.py:447-461`、bias `builder.py:462-463` |
| 無 bias 的 wrapper | `wrappers.py:79-106` `StreamConvT`、`FnConvT` | 對 padding 與 output_padding 做 `zero_time` |
| bias module | `wrappers.py:108-120` `AddBias` | `b.view(shape)`，channel 維是 `-1` |
| 常數 | `streamization/analysis.py:102-106` `_convt_consts` | `tau, D, h` |
| upsample emitter | `builder.py:466-475` `emit_upsample` | `narrow(…, nfr·f)` |
| crop emitter | `builder.py:478-508` | `emit_crop_head`、`_rest_index`、`emit_crop_tail` |
| 空 chunk 測試 | `tests/test_rnn.py:35-56` | hidden 不變 |
| convT state 測試 | `tests/test_convtranspose.py:36-41` | `tau = 2, D = 3, h = 1` |

`emit_rnn` 全文：

```python
# streamization/builder.py:326-368
def emit_rnn(self, n: Node, info: NodeInfo):
    spec = info.spec
    t = spec.time_dim
    src = self._time_src(n, t)
    x = self.lookup(src)
    rank = len(self.infos[src.name].shape)
    fn = spec.recipe_args.get("fn")          # an ATen RNN op (torch.export) instead of a module
    nfr = self.size(x, t)
    x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
    lstm = spec.recipe_args["lstm"]
    if lstm:
        h_in = tuple(self.state_in[st.name] for st in info.states)
    else:
        h_in = self.state_in[info.states[0].name]
    if fn is None:
        self.root[n.target] = self.gm.get_submodule(n.target)
        out = self.g.call_module(n.target, (x1, h_in))
    else:
        rest = map_arg(n.args[2:], self.lookup)
        out = self.g.call_function(fn, (x1, list(h_in) if lstm else h_in, *rest))
    y = self.g.call_function(operator.getitem, (out, 0))
    if fn is not None and lstm:              # flat (out, h, c)
        h1 = tuple(self.g.call_function(operator.getitem, (out, i)) for i in (1, 2))
    else:
        h1 = self.g.call_function(operator.getitem, (out, 1))
    gate = self.gt0(nfr)

    def select(new, old):
        # old + (new - old) * (n > 0)
        d = self.g.call_function(operator.sub, (new, old))
        return self.g.call_function(operator.add, (old, self.g.call_function(operator.mul, (d, gate))))

    y_out = self.narrow(y, t, 0, nfr)
    if lstm:
        hs = h1 if isinstance(h1, tuple) else tuple(self.g.call_function(operator.getitem, (h1, i)) for i in range(2))
        new_h = tuple(select(hs[i], h_in[i]) for i in range(2))
        for st, v in zip(info.states, new_h):
            self.state_out[st.name] = v
        self.env[n] = (y_out, *new_h) if fn is not None else (y_out, new_h)
    else:
        new_h = select(h1, h_in)
        self.state_out[info.states[0].name] = new_h
        self.env[n] = (y_out, new_h)
```

* 第 290 行：當 node 是 ATen 的 RNN op（來自 `torch.export` 的 `aten.lstm.input` 等，或 `export_for_streaming` 寫出的同 schema `streamization::` op；見 `docs/pt2e.md`）而不是 `call_module` 時，`fn` 會被設定。
* 第 333-334 行：`nfr` 與 `pad_to_≥1`（§1.1）。
* 第 336-345 行：state 當作 RNN 的第二個引數傳進去 — GRU 是一個 placeholder，LSTM 是 `(h, c)` 兩個 placeholder 的 tuple。module 以原本的 target 放進新 `root`（第 341 行，和第 12 章 §1.5 的一般 module 一樣，參數共用），以 `call_module` 呼叫；ATen op 則連同其餘引數（weight list 與各個旗標）查表後重新發出（第 344-345 行），LSTM 的 state 以 list 傳入。
* 第 346-350 行：用 `getitem` 拆開輸出。module 回傳 `(y, h1)`，LSTM 的 `h1 = (h, c)`；ATen 的 LSTM 回傳扁平的 `(y, h, c)`，所以 `h1` 直接就是兩個 node。
* 第 351-356 行：gate 與 `select`（§1.2）。`gt0` 是第 12 章 §1.4 的整數小工具，產生 `size > 0` 這個 node。
* 第 358-368 行：輸出 narrow 到 `nfr` 幀；新 state 寫進 `state_out`，而 `env[n]` 存成 tuple，給原圖的 `getitem` 取用（§1.2）— module 是 `(y, (h, c))`，ATen 的 LSTM 是扁平的 `(y, h, c)`，各自對應該 graph 的 `getitem` 所用的索引。

Overlap-add 的核心與 forward / flush 的分岔：

```python
# streamization/builder.py:421-435
Lf = self.max_(0, self.add(self.mul(self.sub(nfr, 1), spec.s), spec.k_eff))
full = self.narrow(full, t, 0, Lf)
full = self.g.call_function(operator.mul, (full, self.gt0(nfr)))
ns = self.mul(nfr, spec.s)
tail = self.state_in[states["tail"].name]
ext = self.pad_time(tail, t, rank, 0, ns)                          # tau + n*s
head = self.g.call_function(operator.add, (self.narrow(ext, t, 0, Lf), full))
rest = self.narrow(ext, t, Lf, self.sub(self.add(tau, ns), Lf))
acc = self.cat([head, rest], t)
if self.final:
    e1 = self.pad_time(acc, t, rank, 0, spec.op)
    self.state_out[states["tail"].name] = self.narrow(acc, t, 0, 0)
else:
    e1 = self.narrow(acc, t, 0, ns)
    self.state_out[states["tail"].name] = self.narrow(acc, t, ns, tau)
```

Drop 計數器：

```python
# streamization/builder.py:437-443
if "drop" in states:
    drop = self.state_in[states["drop"].name]
    Ld = self.size(drop, 0)
    Le = self.size(e1, t)
    d = self.min_(Ld, Le)
    e2 = self.narrow(e1, t, d, self.sub(Le, d))
    self.state_out[states["drop"].name] = self.narrow(drop, 0, 0, self.sub(Ld, d))
```

## 3. 手算範例

### 3.1 `convt_basic`：產生的 forward

`model_zoo/upsample.py:9-11`：ConvTranspose1d(2, 3, k=4, s=2, p=1) → ReLU → ConvTranspose1d(3, 1, k=3, s=1, p=1)。兩層都是 `tau = 2, D = 1, h = 0`（`4 − 2 = 2`、`p = 1`、`1 − 2 − 0 < 0`），所以各有 `tail` 與 `drop`，沒有 `hold`：

```python
import warnings; warnings.simplefilter("ignore")
import torch, torch.nn as nn
from streamization import streamize
from streamization.analysis import _convt_consts
from model_zoo import by_name, Seq
e = by_name("convt_basic"); m, x = e.build(), e.example_input(); r = streamize(m, x)
an = r.analysis.analysis
print([(n, _convt_consts(an.infos[n].spec)) for n in ("body_0", "body_2")])
print([(s.name, s.role, s.init_frames, s.steady_frames) for s in r.state_specs])
```

```
[('body_0', (2, 1, 0)), ('body_2', (2, 1, 0))]
[('s0_body_0_tail', 'tail', 2, 2), ('s1_body_0_drop', 'drop', 1, 0), ('s2_body_2_tail', 'tail', 2, 2), ('s3_body_2_drop', 'drop', 1, 0)]
```

`print(r.forward_gm.code)` 印出的程式碼中，第一層的區塊加上註解（省略 `= None`；第二層相同，只是 `s = 1`、`k = 3`；行號是 `builder.py` 中發出該行的位置）：

```python
def forward(self, x, s0_body_0_tail, s1_body_0_drop, s2_body_2_tail, s3_body_2_drop):
    size = x.size(2)                                            # nfr
    sub = 1 - size
    max_1 = max(0, sub)
    pad = torch.nn.functional.pad(x, [0, max_1])                # x1 = pad_to_≥1                     :482
    body_0__stream = self.body_0__stream(pad)                   # 無 bias / padding 的 convT          :485-486
    sub_1 = size - 1
    mul = sub_1 * 2
    add = mul + 4                                               # (n − 1)·s + k_eff
    max_2 = max(0, add)                                         # Lf                                 :496
    narrow = body_0__stream.narrow(2, 0, max_2)
    gt = size > 0
    mul_1 = narrow * gt                                         # full · (n > 0)                     :498
    mul_2 = size * 2                                            # n·s
    pad_1 = torch.nn.functional.pad(s0_body_0_tail, [0, mul_2]) # ext = tail ++ 零                   :501
    narrow_1 = pad_1.narrow(2, 0, max_2)
    add_1 = narrow_1 + mul_1                                    # head：overlap-add                  :502
    add_2 = 2 + mul_2                                           # tau + n·s（tau 摺疊成 2）
    sub_2 = add_2 - max_2
    narrow_2 = pad_1.narrow(2, max_2, sub_2)                    # rest                               :503
    cat = torch.cat([add_1, narrow_2], 2)                       # acc                                :504
    narrow_3 = cat.narrow(2, 0, mul_2)                          # e1 = 前 n·s 幀                     :509
    narrow_4 = cat.narrow(2, mul_2, 2)                          # 新 tail（tau = 2 幀）              :510
    size_1 = s1_body_0_drop.size(0)                             # 還要丟的幀數                       :514
    size_2 = narrow_3.size(2)
    min_1 = min(size_1, size_2)
    sub_3 = size_2 - min_1
    narrow_5 = narrow_3.narrow(2, min_1, sub_3)                 # e2 = e1[d:]                        :517
    sub_4 = size_1 - min_1
    narrow_6 = s1_body_0_drop.narrow(0, 0, sub_4)               # drop'（縮短 d）                     :518
    size_3 = narrow_5.size(2);  size_3 = None                   # Lb（沒用到：h = 0、沒有 hold）      :526
    body_0__bias = self.body_0__bias(narrow_5)                  # AddBias                           :537-538
    body_1 = getattr(self.body, "1")(body_0__bias)              # ReLU：emit_copy
    ...
    return (body_2__bias, narrow_4, narrow_6, narrow_11, narrow_13)
```

注意 `add_2 = 2 + mul_2`：`tau` 是 Python int，所以 `add(tau, ns)` 把常數摺疊了，只有動態的 `ns` 變成 node（第 12 章 §1.4）。以 `hop = 1` 逐幀餵：

```python
run = r.runner()
print([run.feed(x[..., i:i + 1]).shape[-1] for i in range(6)], [tuple(s.shape) for s in run.states])
```

```
[0, 2, 2, 2, 2, 2] [(1, 3, 2), (0,), (1, 1, 2), (0,)]
```

steady state 每次吐 `2` 幀（`out/call = hop / S = 1 / (1/2) = 2`），但第一次呼叫吐 0 幀（練習 E1 解釋原因）。state 的 shape 從第一幀之後就固定：兩個 tail 各 2 幀，兩個 drop 計數器已經空了。

### 3.2 大 padding：逐次呼叫看 tail、drop、hold

`Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3))` — `tests/test_convtranspose.py:36-41` 的模型，`tau = 2, D = 3, h = 1`。一次餵一幀，看 state `(tail, drop, hold)`：

```python
m2 = Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3)).eval(); x2 = torch.randn(1, 2, 30)
r2 = streamize(m2, x2); run = r2.runner()
for i in range(4):
    y = run.feed(x2[..., i:i + 1])
    print(f"call {i}: out {y.shape[-1]} states {[tuple(s.shape) for s in run.states]}")
tail = run.flush(x2[..., 4:])
print("flush out", tail.shape[-1], "offline", m2(x2).shape[-1])
```

```
call 0: out 0 states [(1, 2, 2), (1,), (1, 2, 0)]
call 1: out 0 states [(1, 2, 2), (0,), (1, 2, 1)]
call 2: out 2 states [(1, 2, 2), (0,), (1, 2, 1)]
call 3: out 2 states [(1, 2, 2), (0,), (1, 2, 1)]
flush out 52 offline 56
```

呼叫 0：累加器吐 `n·s = 2` 幀，drop 計數器（init 3）吞掉兩幀、縮到 1。呼叫 1：再 2 幀，1 幀被丟、1 幀進 `hold`（`h = 1`），沒有輸出。從呼叫 2 起：2 進、2 出，經過 hold 緩衝。這就是第 11 章的 `N1 = 2T, N2 = max(0, 2T − 3), N = max(0, N2 − 1)` — `0, 0, 2, 4, …`。flush 收到剩下的 26 幀，釋放 tail、補 `op = 0` 個零，再從 `cat(hold, e2)` 尾端切掉 `D = 3` 幀：總共 `4 + 52 = 56 = (30 − 1)·2 − 6 + 4` 個 offline 幀。

flush graph 裡看得到兩個差異：`narrow_3 = cat.narrow(2, 0, 0)`（新 tail 是空的；`e1` 是整個累加器）與 `sub_5 = size_3 - 3`（`keep = D = 3` 而不是 `h = 1`）。

### 3.3 `gru_after_valid_conv_warmup`：hidden state 無視空 chunk

`model_zoo/rnn.py:94-107`：Conv1d(2, 3, k=5, s=2)（無 padding）→ permute 成 `(T, B, C)` → GRU。`hop = 2`、lookahead 4：用 1 幀的 chunk 時，前四次呼叫 GRU 什麼都收不到。

```python
e = by_name("gru_after_valid_conv_warmup"); m, x = e.build(), e.example_input(); r = streamize(m, x)
run = r.runner()
for i in range(7):
    before = run.states[-1].norm().item(); y = run.feed(x[..., i:i + 1]); after = run.states[-1].norm().item()
    print(f"call {i}: frames out = {y.shape[0]}, |h| {before:.4f} -> {after:.4f}, changed = {before != after}")
h0 = run.states[-1].clone(); y = run.feed(x[..., 7:7])
print("empty chunk: out", y.shape[0], "h unchanged:", torch.equal(h0, run.states[-1]))
```

```
call 0: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 1: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 2: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 3: frames out = 0, |h| 0.0000 -> 0.0000, changed = False
call 4: frames out = 1, |h| 0.0000 -> 0.5117, changed = True
call 5: frames out = 0, |h| 0.5117 -> 0.5117, changed = False
call 6: frames out = 1, |h| 0.5117 -> 0.5285, changed = True
empty chunk: out 0 h unchanged: True
```

產生的 GRU 區塊（`r.forward_gm.code`，截取）看得到 gate：

```python
    size_1 = permute.size(0)
    sub_3 = 1 - size_1
    max_3 = max(0, sub_3)
    pad_1 = torch.nn.functional.pad(permute, [0, 0, 0, 0, 0, max_3])   # 對 rank-3 tensor 的第 0 維做 pad_to_≥1
    gru = self.gru(pad_1, s1_gru_h)
    getitem = gru[0]
    getitem_1 = gru[1]
    gt = size_1 > 0                                                     # gate
    narrow_2 = getitem.narrow(0, 0, size_1)                             # y_out
    sub_4 = getitem_1 - s1_gru_h
    mul_1 = sub_4 * gt
    add_1 = s1_gru_h + mul_1                                            # h' = h + (h1 − h)·gate
    return (narrow_2, narrow_1, add_1)
```

若是會回傳 state tuple 的 LSTM（`model_zoo/rnn.py:42-52`，`y * 2, (h, c)`），程式碼會多出 `getitem_2 = getitem_1[0]`、`getitem_3 = getitem_1[1]`（builder 發出，`builder.py:360`）、每個 state 各一個 `select`，以及輸出行 `return ((mul_2, (add, add_1)), add, add_1)` — 原始的 `(h, c)` getitem 透過 `env` tuple 解掉，gate 過的 state 同時出現在模型輸出裡與攜帶的 state 裡。

## 4. 練習

**E1.** `convt_basic` 兩個 drop 計數器的 `init = 1`，第一幀之後就空了，而且 `hop = 1` 時 `out/call = 2`。但每次呼叫的輸出是 `[0, 2, 2, 2, …]`。第一幀去哪了？

<details><summary>參考解答</summary>

照第 11 章的幀數追：第 1 層（`s = 2, p = 1, h = 0`）`N = max(0, 2T − 1)`，即 `[0, 1, 3, 5, …]` — 第一幀之後累加器吐 `n·s = 2` 幀，drop 計數器丟 1 幀，**1** 幀到達 ReLU 與第 2 層。第 2 層（`s = 1, p = 1, h = 0`）`N = max(0, N_in − 1) = [0, 0, 2, 4, …]`：它自己的 drop 計數器（init 1）吞掉那唯一的一幀，所以模型吐 0。從第二次呼叫起兩個 drop 都空了，每層每次過 2 幀。用兩層的 `counts` 與「只串流第 1 層」驗證：

```python
e = by_name("convt_basic"); m, x = e.build(), e.example_input(); r = streamize(m, x)
an = r.analysis.analysis
print(an.infos["body_0"].counts[:5].tolist(), an.infos["body_2"].counts[:5].tolist())
run1 = streamize(Seq(m.body[0]), x).runner()
print([run1.feed(x[..., i:i + 1]).shape[-1] for i in range(4)])
```

```
[0, 1, 3, 5, 7] [0, 0, 2, 4, 6]
[1, 2, 2, 2]
```
</details>

**E2.** 用 `AddBias.forward`（`wrappers.py:114-120`）解釋：時間在寬度軸的 2d transposed conv，bias 會被 view 成什麼 shape？為什麼同一個 module 對 `nd = 1` 與 `nd = 2` 都能用？

<details><summary>參考解答</summary>

`shape = [1] * y.dim()`，`shape[y.dim() − nd − 1] = -1`：`y` 是 `(B, C, H, W)`、`nd = 2` 時索引是 `4 − 2 − 1 = 1`，bias 變成 `(1, C, 1, 1)`；`nd = 1`、`(B, C, T)` 時變成 `(1, C, 1)`。不論哪一軸是時間，channel 軸永遠在倒數第 `nd + 1` 個位置，所以 module 只需要 `nd`。
</details>

**E3.** 對 `Conv1d(k=3, p=2)` 之後的 `x[..., 2:][..., :-1]`（`tests/test_analysis.py:144-150` 的 `_Crop` 模型），列出 state、預測 20 幀輸入總共吐幾幀，並說最後一幀去了哪裡。

<details><summary>參考解答</summary>

State：`s0_c_fifo`（fifo，init 2）、`s1_getitem_drop`（drop，init 2，`int8`）、`s2_getitem_1_hold`（hold，steady 1）。`p = 2` 的 conv offline 產生 `20 + 2 = 22` 幀；兩個 crop 剩 `22 − 2 − 1 = 19`。串流總共吐 19 幀（2 幀被計數器丟一次、1 幀永久留在 hold 緩衝）；最後一幀留在 `flush_gm` 回傳的殘餘 `hold` state 裡、永遠不輸出 — 正是 `[..., :-1]` 丟掉的那一幀。這裡直接呼叫 `flush_gm`（而不是 `run.flush()`），才看得到它回傳的殘餘 state：

```python
import sys; sys.path.insert(0, "tests")
from test_analysis import _Crop
torch.manual_seed(0)
mc = _Crop().eval(); xc = torch.randn(1, 2, 20); rc = streamize(mc, xc)
print([(s.name, s.role, s.init_frames, s.steady_frames) for s in rc.state_specs])
run = rc.runner(); outs = [run.feed(xc[..., i:i + 1]) for i in range(20)]
y, *residual = rc.flush_gm(xc[..., 20:], *run.states)
outs.append(y)
print(sum(o.shape[-1] for o in outs), mc(xc).shape[-1], torch.allclose(torch.cat(outs, -1), mc(xc), atol=1e-6), [tuple(s.shape) for s in residual])
```

```
[('s0_c_fifo', 'fifo', 2, 2), ('s1_getitem_drop', 'drop', 2, 0), ('s2_getitem_1_hold', 'hold', 0, 1)]
19 19 True [(1, 2, 2), (0,), (1, 2, 1)]
```

最後一個殘餘 state `(1, 2, 1)` 就是 hold 裡那一幀。
</details>

**E4.** 為什麼 flush graph 可以把新的 `tail` 設成 `narrow(acc, t, 0, 0)`（空的）而不是 `tau` 幀？

<details><summary>參考解答</summary>

flush 時沒有下一個輸入幀，所以累加器最後 `tau` 幀已經是最終值：不會再有東西加上去。`e1 = pad(acc, right = op)` 釋放整個累加器（加上 output padding），接著 `keep = D` 的切割移除 offline `padding=p` 會從尾端移除的幀。但 flush graph 仍要為每個 state 回傳一個值：`emit_output` 依 `state_specs` 的順序輸出所有新 state（第 12 章 §1.3），空的 tail 就是 tail 那個位置的值。`StreamRunner.flush` 只取回傳值的第一項，接著把 state 重設回初始值（`runner.py:40-45`），所以這些殘餘 state 不會再被用到。
</details>

## 下一章

[第 14 章 — Runner 與 report](ch14_runner_and_report_zh.md)：驅動 `forward_gm` / `flush_gm` 的薄薄一層 `StreamRunner`、`verify_equivalence`，以及 `Report` 表格、`to_dict()` 與實測 working buffer 是怎麼產生的。
