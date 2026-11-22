# 第 1 章 — 總覽：offline 與 streaming

[← 回大綱](table_of_content_zh.md) · English: [ch01_overview.md](ch01_overview.md) · 下一章：[第 2 章 — `torch.fx` 入門](ch02_torch_fx_primer_zh.md)

## 目標

* 了解「streamization」是什麼，以及為什麼「把模型直接套在每個 chunk 上」是錯的。
* 認識公開 API（`streamize`、`StreamizeResult`、`StreamRunner`）與背後的六階段 pipeline。
* 能跑 examples 與測試套件，並看懂分析報表的每一欄。

先備知識：PyTorch 基礎（`nn.Conv1d`、padding、stride）。還不需要懂 `torch.fx`。

## 1. 觀念

### 1.1 Offline 與 streaming

**Offline** 序列模型一次看到整條序列：`y = model(x)`，`x` 例如是 `(B, C, T)`。**Streaming** 模型則是分段（chunk）收到序列，每收一段就要輸出「已經可以確定」的那部分 `y`，並在呼叫之間攜帶一些 **state**。

本 repo 把前者「自動且精確地」轉成後者：不論 `x` 怎麼切塊，

```
torch.cat([y_1, ..., y_n, y_tail], time)  ==  model(x)      （allclose，rtol=1e-5，atol=1e-6）
```

你只需要提供模型（`nn.Module` 或已 trace 的 `fx.GraphModule`）、一個範例輸入，以及哪一軸是時間。

### 1.2 為什麼「天真做法」會錯

以兩層 kernel 3、`padding=1` 的卷積為例。若直接把 offline 模型套在每 3 幀的 chunk 上再串起來，每個 chunk 邊界都會被補零，而 offline 模型從來沒有這樣做：

```python
naive = torch.cat([m(x[..., i:i+3]) for i in range(0, 12, 3)], -1)
(naive - m(x)).abs().max()          # 0.2009...  → 錯了
```

每個邊界都壞掉兩件事：這一層看不到前一個 chunk 的最後幾幀（**context，上下文**），也看不到下一個 chunk 的前幾幀（**lookahead，前瞻**）。修法正是這個 library 幫你建的東西：每個有視窗的層都保留一小段過去輸入幀的 FIFO，並且只吐出「已經完全確定」的輸出幀；需要未來輸入的幀先扣住，等下一次呼叫，或等串流結束時的 `flush()`。

### 1.3 十行 API

```python
import torch, torch.fx as fx
from streamization import streamize

gm = fx.symbolic_trace(model.eval())
result = streamize(gm, example_input, time_dim=-1)   # 分析 + 建圖

print(result.analysis)          # 每個 node 一列的表格 + 摘要（hop、receptive field、lookahead、buffer）

runner = result.runner()        # 幫你保管 state
for chunk in chunks:            # 任意長度；用 result.hop 可讓每次呼叫的 shape 固定
    y = runner.feed(chunk)      # warm-up 期間可能比預期短
y_tail = runner.flush()         # 串流結尾：吐出剩下的幀
```

`streamize()` 回傳 `StreamizeResult`，欄位如下（README「What you get」）：

| 欄位 | 意義 |
|---|---|
| `forward_gm` | `forward(x_chunk, *states) -> (y_chunk, *new_states)`；純函數、無副作用 |
| `flush_gm` | `flush(x_last, *states) -> (y_tail, *residual_states)`；`x_last` 可以是空的 |
| `state_specs` | 每個攜帶的 tensor 一個 `StateSpec`：所屬 node、角色、符號 shape、dtype、init / steady / max 幀數 |
| `init_state(batch_size)` | 初始 state（left padding 的值、RNN 的零 hidden state） |
| `hop`、`min_hop` | 每次呼叫的幀數；若是 `min_hop` 的倍數，warm-up 後每次呼叫的 shape 都固定 |
| `analysis` | `Report`（表格、`to_dict()`、keeping / working buffer） |

### 1.4 六階段 pipeline

tracing 與 (1)–(4) 都在 `streamize()` 裡（`streamization/__init__.py:61-96`），跑完回傳 `StreamizeResult`；(5) 是拿到結果之後才用 `result.runner()` 建立的。圖中每個箭頭旁寫的是那一階段做什麼，箭頭之間是它產生的東西：

```
nn.Module
  │  torch.fx.symbolic_trace
  ▼
fx.GraphModule
  │  (1) axis.classify_graph
  │      每個 node：時間軸在哪一維？
  │      是哪一種 op？
  ▼
NodeInfo / TemporalSpec（每個 node 一份）
  │  (2) analysis.analyze
  │      S, a, b（receptive field）、最小 hop、
  │      幀數模擬 N(T)、state 大小
  ▼
Analysis + StateSpecs
  │  (3) builder.build_graphs
  │      每個 temporal node 改寫成
  │      cat(state, x) → 計算 → narrow，
  │      forward、flush 各建一張
  ▼
forward_gm + flush_gm
  │  (4) report.Report
  │      表格 + 實測的 working buffer
  ▼
StreamizeResult（streamize() 回傳）
  ┊  (5) runner.StreamRunner（result.runner()）
  ┊      feed / flush / run，
  ┊      concat_outputs、verify_equivalence
```

| 階段 | 檔案 | 章節 |
|---|---|---|
| tracing | `torch.fx` | [ch02](ch02_torch_fx_primer_zh.md) |
| (1) 時間軸追蹤 + op 分類 | `streamization/axis.py`、`streamization/registry.py` | [ch08](ch08_axis_tracking_zh.md)、[ch09](ch09_registry_op_handlers_zh.md) |
| (2) 時間分析 | `streamization/analysis.py` | [ch10](ch10_analysis_rf_pass_zh.md)、[ch11](ch11_analysis_counts_and_states_zh.md) |
| (3) 建圖 | `streamization/builder.py` | [ch12](ch12_builder_window_and_sync_zh.md)、[ch13](ch13_builder_rnn_convt_upsample_crop_zh.md) |
| (4) report、(5) runner | `streamization/report.py`、`streamization/runner.py` | [ch14](ch14_runner_and_report_zh.md) |

分析階段依賴的「觀念」（receptive field、對齊、分數幀率、FIFO 語意）在第 3–6 章；先讀完再進程式碼。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 進入點 | `streamization/__init__.py:20` `streamize(model, example_input, time_dim=-1, hop=None, batch_dim=0, length_step=None)` | 收到 `nn.Module` 會先 trace |
| 呼叫各階段 | `__init__.py:79-81` | `classify_graph` → `analyze` → `build_graphs` |
| 組裝結果 | `__init__.py:86-95` | `StreamizeResult(...)`，再 `Report.from_analysis` |
| 結果型別 | `streamization/temporal.py:164-207` `StreamizeResult` | `init_state()`、`runner()` |
| runner | `streamization/runner.py:22-61` `StreamRunner` | `feed`、`flush`、`run`、`reset` |
| 等價性檢查 | `streamization/runner.py:148-177` `verify_equivalence` | 所有測試都用它 |

`streamize()` 的核心：

```python
# streamization/__init__.py:63-81
baked: list = []                  # (node, tensor) whose values, rather than the tensor, end up in the result
given = model if isinstance(model, fx.GraphModule) else symbolic_trace(model, baked)
stripped = normalize_exported(given, prune=False)
# the probes run the model, which may write into its input
example_input = tree_map(lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, example_input)
gm = out_of_place(stripped, example_input, time_dim, batch_dim, length_step)
if stripped is not given:         # export's dead nodes; only now, as an unused in-place write looks dead before
    gm.graph.eliminate_dead_code()
    gm.recompile()
with _buffers_preserved(gm):      # the mask sub-graphs and the position probes run at probe lengths
    gm = banded_sdpa_as_window(gm, example_input, time_dim, baked)
    gm = positions_as_frame_index(gm, example_input, time_dim, batch_dim, length_step)
if subpixel_convtranspose is not False:
    from .rewrite import subpixel_convtranspose as subpixel
    gm = subpixel(gm, only_quantized=subpixel_convtranspose is None, baked=baked)
with _buffers_preserved(gm):      # the shape probes run the graph: keep observers / running stats as they were
    infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)          # stage 1
an = analyze(gm, infos, hop=hop, time_dim=time_dim, int_state=int_state)     # neither runs the model  # stage 2
fwd, fls = build_graphs(gm, an)                                                      # stage 3
```

runner 刻意寫得很簡單，因為產生的 graph 是「純函數」：

```python
# streamization/runner.py:34-45
def feed(self, chunk):
    out = self.result.forward_gm(chunk, *self.states)
    self.states = list(out[1:])
    return out[0]

def flush(self, last=None):
    if last is None:
        last = _empty_chunk(...)            # 一個 0 幀、shape 正確的 chunk
    out = self.result.flush_gm(last, *self.states)
    self.reset()
    return out[0]
```

## 3. 手算範例：`examples/crnn.py`

先跑一次：

```bash
.venv/bin/python examples/crnn.py
```

模型（`examples/crnn.py:17-31`）是 Conv1d(k=5, s=2, p=2) → ReLU → Conv1d(k=3, p=1) → ReLU → residual add → MaxPool1d(2) → GRU → Linear。輸出（`examples/output/crnn/report.txt`）開頭是每個 node 一列的表格：

```
node      kind      k s pl pr S rate a    b rf  lookahead in/call out/call state_frames keeping_bytes live_bytes
x         pointwise - - -  -  1 1    0    0 1   0         4       4        0            0             -
c1        window    5 2 2  2  2 1/2  -2   2 5   2         4       2        4            16            416
relu      pointwise - - -  -  2 1/2  -2   2 5   2         2       2        0            0             448
c2        window    3 1 1  1  2 1/2  -4   4 9   4         2       2        2            64            576
relu_1    pointwise - - -  -  2 1/2  -4   4 9   4         2       2        0            0             512
add       sync      - - -  -  2 1/2  -4   4 9   4         2       2        1            32            544
pool      window    2 2 0  0  4 1/4  -4   6 11  6         2       1        fixed        0             480
transpose layout    - - -  -  4 1/4  -4   6 11  6         1       1        0            0             352
gru       rnn       - - -  -  4 1/4  -inf 6 inf 6         1       1        fixed        64            512
getitem   layout    - - -  -  4 1/4  -inf 6 inf 6         1       1        0            0             -
fc        pointwise - - -  -  4 1/4  -inf 6 inf 6         1       1        0            0             400

min hop = 4 frames, hop = 4; S_out = 4; receptive field = inf input frames; lookahead = 6 input frames
keeping buffer = 176 bytes (steady), 208 bytes (max during warm-up)
working buffer = 576 bytes (peak at node 'c2__stream')
```

怎麼讀 `c1` 這一列：

* `kind=window`、`k=5, s=2, pl=2, pr=2` — 滑動視窗 op，kernel 5、stride 2、左右各 padding 2。
* `S=2, rate=1/2` — 每 **2** 個網路輸入幀產生 1 個輸出幀（累積 stride）。第 3 章。
* `a=-2, b=2` — 輸出幀 `j` 依賴輸入幀 `[2j-2, 2j+2]`；`rf = b-a+1 = 5`。第 3 章。
* `lookahead=2` — 要吐出輸出 `j`，需要看到輸入直到 `2j+2`，也就是「未來」2 幀。第 6 章。
* `in/call=4, out/call=2` — 以最小 hop（每次 4 個輸入幀）呼叫時，這個 node 吃 4 幀、吐 2 幀。
* `state_frames=4, keeping_bytes=16` — 它的 FIFO 在 steady state 保存 4 幀的 `(1, 1, T)` 輸入。

摘要行的意思：請以 **4** 幀的倍數餵網路（MaxPool 把 conv 的減半再減半）；輸出是 1/4 的幀率；GRU 讓 receptive field 往過去方向 **無限**；整個網路要先看到 **6** 個未來輸入幀才能吐出第一個輸出幀。接著腳本逐 chunk 串流並印出

```
hop = 4 frames; per-call output frames: [0, 1, 1, 1, 1, 1, 1, 1] ... ; max |stream - offline| = 5.96e-08
```

第一次呼叫吐 **0** 幀（lookahead 6 > 只餵了 4 幀），之後每次吐 1 幀（4 個輸入幀 / `S_out = 4`），而串流結果與 offline 相等到浮點精度。

### 一個更小、可以玩的模型

```python
import torch, torch.nn as nn, warnings; warnings.simplefilter("ignore")
from streamization import streamize
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
x = torch.randn(1, 1, 12)
r = streamize(m, x)
run = r.runner()
outs = [run.feed(x[..., i:i+3]) for i in range(0, 12, 3)]
tail = run.flush()
print([o.shape[-1] for o in outs], tail.shape[-1])                       # [1, 3, 3, 3] 2
print(torch.allclose(torch.cat(outs + [tail], -1), m(x), rtol=1e-5, atol=1e-6))   # True
```

兩層 `padding=1` 的 conv 各有 1 幀 lookahead，合計 2：第一個 3 幀的呼叫只能吐 1 幀，最後 2 幀要等 `flush()`，它會依序注入每一層的 right zero padding。

## 4. 練習

**E1.** 在 CRNN 報表中，為什麼 `relu` 的 `in/call` 是 2，而 `x` 的是 4？

<details><summary>參考解答</summary>

`in/call = hop / 輸入的 S`。`relu` 的輸入是 `c1`，累積 stride `S = 2`，所以每次 4 幀的呼叫它收到 `4 / 2 = 2` 幀。`x` 是 placeholder，`S = 1`，收到全部 4 幀。（`analysis.py:404-409`。）
</details>

**E2.** 用上面的兩層 conv 小模型，依序餵 `[0:1], [1:1], [1:6], [6:12]`（中間有一個空 chunk！）再 `flush()`。先預測每次呼叫吐幾幀，再驗證。

<details><summary>參考解答</summary>

lookahead 是 2 幀，所以餵 1 幀後：吐 0；空 chunk 後：仍 0；累積 6 幀後：`6 - 2 = 4`；累積 12 幀後：`12 - 2 - 4 = 6`；`flush()` 吐最後 2 幀。實際印出 `[0, 0, 4, 6]` 且 `allclose == True`。空 chunk 是合法的（測試套件刻意會餵空 chunk，`tests/conftest.py:42-49`）。
</details>

**E3.** 把 `examples/crnn.py` 的 `MaxPool1d(2)` 改成 `MaxPool1d(3)`（改在暫存副本上）再跑一次。`min hop` 變成多少？為什麼？

<details><summary>參考解答</summary>

`min hop` 變成 6：累積 stride 依序是 1, 2, 2, 2, 2, **6**（`2 × 3`），而最小 hop 是所有累積 stride 分子的 `lcm`（`analysis.py:367-372`），即 `lcm(1, 2, 6) = 6`。第 5 章會解釋這條規則，包含分數的情況。
</details>

**E4.** 跑完整測試套件與 receptive-field 範例：

```bash
.venv/bin/python -m pytest -p no:logging -p no:warnings
.venv/bin/python examples/rf_backbones.py
```

哪個測試檔會跑遍 model zoo 的每個模型？每個模型試幾種 hop？

<details><summary>參考解答</summary>

`tests/test_model_zoo.py`（27 行）呼叫 `tests/conftest.py:12` 的 `assert_streams_equal`，它對每個模型試 `{1, H, 2H, H+1, L//3, L}` 這些 hop，外加兩組隨機切塊（含 0 長度 chunk）。第 15 章。
</details>

## 下一章

[第 2 章 — `torch.fx` 入門](ch02_torch_fx_primer_zh.md)：讀懂其餘程式碼所需的那一點點 `torch.fx`。
