# 第 14 章 — Runner 與 report

[← 回大綱](table_of_content_zh.md) · English: [ch14_runner_and_report.md](ch14_runner_and_report.md) · 下一章：[第 15 章 — Model zoo 與測試套件](ch15_model_zoo_and_tests_zh.md)

## 目標

* 讀懂 `StreamRunner`（`reset / feed / flush / run`）、`_empty_chunk`、`concat_outputs` 與 `verify_equivalence` — 驅動 `forward_gm` / `flush_gm` 的薄薄一層，也是所有測試依賴的東西。
* 讀懂 `Report`：`rows()` 的每一欄如何從 `NodeInfo` / `StateSpec` 推導、`to_dict()` 與 `to_table()` 含什麼、純量屬性 `receptive_field / effective_stride / effective_padding` 與它們在 google-research 詞彙中的對應。
* 讀懂 `measure_working_buffer`：一個記錄 tensor storage、計算峰值 liveness（存活量）的 `fx.Interpreter`。
* 手算重現 CRNN 的 keeping buffer（176 / 208 bytes），並拆解 576 bytes 的 working-buffer 峰值。

先備知識：[第 1 章](ch01_overview_zh.md)（API）、[第 6 章](ch06_exact_fifo_semantics_zh.md) §1.7（keeping 與 working buffer 的定義）、[第 11 章](ch11_analysis_counts_and_states_zh.md)（`StateSpec`）、[第 12 章](ch12_builder_window_and_sync_zh.md)（`meta["orig"]`、輸出 tuple）。

## 1. 觀念

### 1.1 Runner

產生的 graph 是純函數 — `forward(x, *states) -> (y, *new_states)` — 所以 `StreamRunner`（`runner.py:22-61`）只需要保管 state list：

* `reset()`：`states = result.init_state(batch_size, device, dtype)`（left padding 的值、零或常數的 RNN state，第 11 章）。
* `feed(chunk)`：呼叫 `forward_gm`，把 `out[1:]` 留作新 state，把 chunk 記在 `_last`，回傳 `out[0]`。
* `flush(last=None)`：用 `last` 呼叫 `flush_gm`；沒給就用一個**空 chunk**；然後 `reset()`，回傳 tail。`_empty_chunk`（`:12-19`）把 `_last` narrow 成 0 幀 — 與使用者一直餵的東西有相同 shape、dtype、device — 還沒餵過任何東西時退回 `zeros(input_shape，時間軸 = 0)`。
* `run(x, hop=None, chunk_sizes=None)`：把 `x` 切成 `hop` 大小的 chunk（預設 `result.hop`，餘數是最後一個較短的 chunk）或明確的 `chunk_sizes`（總和必須等於長度 — 否則 `AssertionError`），逐一餵入、flush，再 `concat_outputs`。

### 1.2 `concat_outputs`：輸出是 pytree

模型可能回傳 tuple / 巢狀結構，例如 LSTM 的 `(y, (h, c))`。`streamize()` 記下 `result.output_time_dims`（`__init__.py:85, 91`）：同樣的樹，每個葉子是它的時間維或 `None`。`concat_outputs`（`runner.py:133-145`）攤平每個 chunk 的輸出，有時間維的葉子用 `torch.cat` 串起來，沒有的取**最後一個** chunk 的值（最終 hidden state 就是最後一個 chunk 之後的那個），再把樹組回去。

### 1.3 `verify_equivalence`

`verify_equivalence(gm, result, x, hops=(None,), rtol=1e-5, atol=1e-6, chunk_sizes=None, min_scale=None)`（`runner.py:148-177`）先算一次 `ref = gm(x)`，要求每個浮點輸出的峰值至少 `min_scale`（預設 `100 · atol`，否則 `allclose` 分不出它和全 0），對每個 hop（或那一組明確的 `chunk_sizes`）用新的 runner 串流 `x`，攤平兩邊結果，斷言葉子數相同、斷言 **shape 相等**（少一幀或多一幀是硬錯誤，不是數值問題）、累積最差的 `max |a − b|`、斷言 `allclose`，最後回傳最差誤差。`assert_streams_equal`（`tests/conftest.py:12-47`）在 float64 下用 `{1, H, 2H, H+1, L//3, L}` 與兩組隨機切塊呼叫它（ch15）。

### 1.4 `Report`

`Report`（`report.py:94-214`）包住第 10–11 章的 `Analysis`，加上實測的 `working_bytes` 與 `working_peak_node`。`Report.from_analysis(an, result)`（`:98-108`）在 `streamize()` 最後被呼叫（`__init__.py:95`）：把自己存到 result 上、量 working buffer，並把每個 node 的峰值複製到 `NodeInfo.live_bytes_here`。

純量（`:111-146`），對照 README 的 google-research / Distill 詞彙（輸出 `j` 讀輸入 `[j·S − padding, j·S − padding + rf − 1]`）：

| 屬性 | 值 | 參考名稱 |
|---|---|---|
| `receptive_field` | 輸出的 `rf = b − a + 1`（RNN 之後是 `inf`） | receptive field |
| `effective_stride` | `S_out` | effective stride |
| `effective_padding` | 輸出的 `−a`；`a = −inf` 時是 `None` | effective padding |
| `lookahead` | `max(b, 0)` | — |
| `keeping_bytes`、`keeping_bytes_max` | `StateSpec.bytes_steady / bytes_max` 的總和 | — |

`rows()`（`:149-168`）對每個有 `S` 的 node 建一個 dict，來源是 node 的 `TemporalSpec` 與 `NodeInfo`：

| 欄 | 來源 |
|---|---|
| `k`、`s` | `k_eff`、`s` — 只有 WINDOW 與 CONVT |
| `pl`、`pr` | WINDOW：`pl`、`pr`；CONVT：`pl = p`（時間軸 padding）、`pr = -` |
| `S, rate, a, b, rf, lookahead` | `NodeInfo`（第 10 章） |
| `in/call`、`out/call` | `in_frames_per_call`、`out_frames_per_call`（第 11 章） |
| `state_frames` | 該 node 時間 state 的 `steady_frames` 總和；只有固定 shape（RNN）state 時是 `"fixed"`；否則 0 |
| `keeping_bytes` | 該 node state 的 `bytes_steady` 總和 |
| `live_bytes` | 下面量到的 `live_bytes_here`，從未存活時是 `-` |

`to_dict()`（`:170-183`）可 JSON 序列化：純量、`states`（每個 `StateSpec` 一項，含幀數與 bytes）、`nodes`（rows，`Fraction` 與 float 經 `_fmt` 轉字串）、`sync`（`Analysis.sync_details()`：每個多輸入 node 各分支的 `[a, b]`、centre、`delay_steady / delay_max` 與 `misaligned` 旗標）。`to_table()`（`:185-209`）就是 `report.txt` 的文字：對齊的欄位、摘要行、branch alignment 區塊；`str(report)` 相同。

### 1.5 量測 working buffer

`measure_working_buffer(result)`（`report.py:37-75`）回答「一次 steady-state 的 forward 呼叫中，同時存活的 tensor storage 最多有幾 bytes？」：

1. 建一個 `hop` 幀的隨機 chunk，用 `n_warmup = min(64, ceil((floor(lookahead) + 1) / hop) + 2)` 次 feed **暖機**一個 runner，讓 state 達到 steady 大小。
2. 再用 `_LiveTracker(forward_gm)`（`:18-34`）跑一次：這是個 `fx.Interpreter`，它的 `run_node` 對每個 node 記下輸出 tensor 的 **untyped storage** 的 `(data_ptr, nbytes)` 集合（空 tensor 跳過）。記的是 storage 而非 tensor：`narrow` view 加進去的 `(ptr, nbytes)` 和它的 base 相同，因此永遠不會重複計算。
3. Liveness：`last_use[n]` 是最後一個使用 `n` 的 node 索引（`:59-60`）。在第 `i` 步，存活集合是所有 `m ≤ i` 且 `last_use[m] ≥ i` 的 node（`output` node 永遠算）的 storage 聯集；總量是該集合的 `nbytes` 總和。對 `i` 取峰值與發生的 node 就是回報的 `working_bytes` / `working_peak_node`；每個原始 node（透過 `meta["orig"]`，第 12 章）的最大總量存在 `per_orig` → `live_bytes_here`（placeholder 跳過）。

因為算的是 storage，一個是上次呼叫的 `cat` buffer 之 view 的 state 會讓整個 buffer 存活：tracker 對 `s0_c1_fifo` 記到 32 bytes，雖然這個 state 只有 4 幀 × 4 bytes = 16。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 空 chunk | `streamization/runner.py:12-19` `_empty_chunk` | 把 `_last` narrow 成 0 幀，否則用零 |
| runner | `runner.py:22-61` `StreamRunner` | `reset :30`、`feed :34`、`flush :40`、`run :47` |
| chunk 大小檢查 | `runner.py:59` | `"chunk_sizes must sum to the sequence length"` |
| 輸出 pytree | `runner.py:133-145` `concat_outputs` | 非時間葉子取 `items[-1]`（`:73`） |
| 等價性 | `runner.py:148-177` `verify_equivalence` | shape 斷言 `:154`、worst `:156`、allclose `:157` |
| storage 記錄器 | `streamization/report.py:18-34` `_LiveTracker` | `untyped_storage()` 在 `:31` |
| working buffer | `report.py:37-75` `measure_working_buffer` | `n_warmup :50`、`last_use :60`、峰值 `:69`、`per_orig :74` |
| report 接線 | `report.py:100-110`、`streamization/__init__.py:95` | `Report.from_analysis(an, res)` |
| 純量 | `report.py:113-148` | `effective_stride`、`effective_padding`、`keeping_bytes` |
| rows / dict / table | `report.py:151-170`、`:170-183`、`:185-209` | `state_frames` 在 `:164` |
| 測試 | `tests/test_report.py:15-25`、`:28-40`、`:43-51` | keeping 對實測、峰值下界、dict |

Runner 的核心：

```python
# streamization/runner.py:34-45
def feed(self, chunk: torch.Tensor):
    out = self.result.forward_gm(chunk, *self.states)
    self.states = list(out[1:])
    self._last = chunk
    return out[0]

def flush(self, last: Optional[torch.Tensor] = None):
    if last is None:
        last = _empty_chunk(self.result, self._last, self.batch_size, self.device, self.dtype)
    out = self.result.flush_gm(last, *self.states)
    self.reset()
    return out[0]
```

Storage 記錄器與 liveness 迴圈：

```python
# streamization/report.py:25-34
def run_node(self, n):
    out = super().run_node(n)
    leaves, _ = tree_flatten(out)
    st = set()
    for l in leaves:
        if isinstance(l, torch.Tensor) and l.numel() > 0:
            s = l.untyped_storage()
            st.add((s.data_ptr(), s.nbytes()))
    self.records.append((n, st))
    return out
```

```python
# streamization/report.py:61-76
for n in nodes:
    last_use[n] = max([index[u] for u in n.users if u in index] + [index[n]])
store = dict(tracker.records)
peak, peak_node, per_orig = 0, None, {}
for i, n in enumerate(nodes):
    live = set()
    for m in nodes[: i + 1]:
        if last_use[m] >= i or m.op == "output":
            live |= store[m]
    total = sum(nb for _, nb in live)
    if total > peak:
        peak, peak_node = total, n.name
    if n.op == "placeholder":
        continue
    orig = n.meta.get("orig", n.name)
    per_orig[orig] = max(per_orig.get(orig, 0), total)
```

## 3. 手算範例

### 3.1 CRNN 的 `to_dict()`

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "examples")
import json, torch, torch.fx as fx
from streamization import streamize
from crnn import CRNN
torch.manual_seed(0)
model = CRNN().eval(); x = torch.randn(1, 1, 256); gm = fx.symbolic_trace(model)
r = streamize(gm, x); rep = r.analysis; d = rep.to_dict()
print(list(d))
print({k: d[k] for k in ("min_hop", "hop", "receptive_field", "lookahead", "S_out", "keeping_bytes_steady", "keeping_bytes_max", "working_bytes", "working_peak_node")})
for s in d["states"]: print(" ", s)
print(json.dumps(d["sync"]))
print(d["nodes"][1])
```

```
['min_hop', 'hop', 'receptive_field', 'lookahead', 'S_out', 'keeping_bytes_steady', 'keeping_bytes_max', 'working_bytes', 'working_peak_node', 'states', 'nodes', 'sync']
{'min_hop': 4, 'hop': 4, 'receptive_field': inf, 'lookahead': 6.0, 'S_out': '4', 'keeping_bytes_steady': 176, 'keeping_bytes_max': 208, 'working_bytes': 576, 'working_peak_node': 'c2__stream'}
  {'name': 's0_c1_fifo', 'owner': 'c1', 'role': 'fifo', 'shape': ('B', 1, 'T'), 'dtype': 'torch.float32', 'init_frames': 2, 'steady_frames': 4, 'max_frames': 4, 'bytes_steady': 16, 'bytes_max': 16}
  {'name': 's1_c2_fifo', 'owner': 'c2', 'role': 'fifo', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 1, 'steady_frames': 2, 'max_frames': 2, 'bytes_steady': 64, 'bytes_max': 64}
  {'name': 's2_add_sync_relu', 'owner': 'add', 'role': 'sync', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 1, 'max_frames': 1, 'bytes_steady': 32, 'bytes_max': 32}
  {'name': 's3_pool_fifo', 'owner': 'pool', 'role': 'fifo', 'shape': ('B', 8, 'T'), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 0, 'max_frames': 1, 'bytes_steady': 0, 'bytes_max': 32}
  {'name': 's4_gru_h', 'owner': 'gru', 'role': 'h', 'shape': (1, 'B', 16), 'dtype': 'torch.float32', 'init_frames': 0, 'steady_frames': 0, 'max_frames': 0, 'bytes_steady': 64, 'bytes_max': 64}
[{"node": "add", "S": "2", "misaligned": false, "centre_spread": "0", "branches": [{"input": "relu_1", "a": "-4", "b": "4", "centre": "0", "delay_steady": 0, "delay_max": 0}, {"input": "relu", "a": "-2", "b": "2", "centre": "0", "delay_steady": 1, "delay_max": 1}]}]
{'node': 'c1', 'kind': 'window', 'k': 5, 's': 2, 'pl': 2, 'pr': 2, 'S': '2', 'rate': '1/2', 'a': '-2', 'b': '2', 'rf': '5', 'lookahead': '2', 'in/call': '4', 'out/call': '2', 'state_frames': 4, 'keeping_bytes': 16, 'live_bytes': 416}
```

`sync` 項就是 `report.txt:20` 那行 `branch alignment` 的結構化版本：兩個分支的 centre 都是 0（`aligned`），`relu` 分支被延遲 1 幀 — 就是 `s2_add_sync_relu` state。純量 `receptive_field` 是 `inf`（GRU），同樣原因 `effective_padding` 是 `None`；第 1 章的兩層 conv 小模型則是 `rf = 5, S = 1, effective_padding = 2`：輸出 `j` 讀 `[j − 2, j + 2]`。

### 3.2 手算 keeping bytes

時間 state 的 `bytes_steady = steady_frames × frame_numel × itemsize`（`frame_numel` 用範例 batch `B = 1`），固定 shape 的 GRU state 是 `1 × B × 16` 個 float：

```
s0_c1_fifo        4 幀 × (1·1)  × 4 B =  16
s1_c2_fifo        2 幀 × (1·8)  × 4 B =  64
s2_add_sync_relu  1 幀 × (1·8)  × 4 B =  32
s3_pool_fifo      0 幀 × (1·8)  × 4 B =   0
s4_gru_h          (1·1·16)      × 4 B =  64
                                 steady = 176 B
max：pool FIFO 1 幀 → +32           max = 208 B
```

用 runner 實際量：以 hop 4 餵完整個輸入，再把 state 的 bytes 加總。

```python
run = r.runner()
for k in range(0, 256, 4):
    run.feed(x[..., k:k + 4])
print([tuple(s.shape) for s in run.states], sum(s.numel() * s.element_size() for s in run.states))
```

```
[(1, 1, 4), (1, 8, 2), (1, 8, 1), (1, 8, 0), (1, 1, 16)] 176
```

`tests/test_report.py:15-25` 對 zoo 的 `crnn` 模型做同樣的檢查：實際 state 的 bytes 必須等於 `keeping_bytes`。

### 3.3 576 bytes 的 working-buffer 峰值

重現 `measure_working_buffer` 的步驟（暖機 4 次，和 `:50` 算出的 `n_warmup` 相同），列出峰值 node `c2__stream` 那一步存活的每一塊 storage，以及記錄到它的 node：

```python
from streamization.report import _LiveTracker
xs = torch.randn(1, 1, 4); run = r.runner()
for _ in range(4): run.feed(xs)
tr = _LiveTracker(r.forward_gm); tr.run(xs, *run.states)
nodes = [n for n, _ in tr.records]; index = {n: i for i, n in enumerate(nodes)}
last_use = {n: max([index[u] for u in n.users if u in index] + [index[n]]) for n in nodes}
store = dict(tr.records)
i = next(k for k, n in enumerate(nodes) if n.name == "c2__stream")
live = {}
for m in nodes[: i + 1]:
    if last_use[m] >= i or m.op == "output":
        for s in store[m]:
            live.setdefault(s, []).append(m.name)
print(sum(nb for _, nb in live), sorted((nb, names) for (_, nb), names in live.items()))
byname = {n.name: s for n, s in tr.records}
print([nb for _, nb in byname["s0_c1_fifo"]], byname["pad_1"] == byname["cat_1"], r.analysis.working_bytes, r.analysis.working_peak_node)
```

```
576 [(32, ['narrow_1']), (64, ['c2__stream']), (64, ['relu']), (64, ['s4_gru_h']), (96, ['s2_add_sync_relu']), (128, ['cat_1']), (128, ['pad_1'])]
[32] False 576 c2__stream
```

第二行確認 §1.5 的說法：placeholder `s0_c1_fifo` 的 storage 是 32 bytes；`pad_1` 和 `cat_1` 是兩塊不同的 storage；報表的 `working_bytes` 與峰值 node 也和這裡相同。

在 `c2__stream` 這七個 storage 同時存活：conv 輸出（2 幀 × 8 ch × 4 B）、`cat_1`（4 幀的 `c2` buffer，新 state 還需要它）、`narrow_1`（新的 `c1` state — 一個 view，讓 8 幀、32 B 的 `cat` storage 存活）、`pad_1`（一份全新的 128 B 複本：`F.pad` 即使是 `[0, 0]` 也會配置）、`relu`（sync 區塊稍後要用）、進來的 sync state（96 B — 上次呼叫 3 幀 `cat_2` 的 view）、以及 `s4_gru_h`：`64 + 128 + 32 + 128 + 64 + 96 + 64 = 576`。`per_orig` 把這個最大值歸給 `c2`（表格中 `live_bytes = 576`），而 `tests/test_report.py:28-40` 用 `chunk + keeping + 最寬的中間值` 給峰值一個下界。

### 3.4 `verify_equivalence` 與明確 chunk 大小的 `run`

```python
from streamization.runner import verify_equivalence
print(verify_equivalence(gm, r, x, chunk_sizes=[3, 0, 9, 100, 1, 143]))
print(verify_equivalence(gm, r, x, hops=(1, 4, 12, 64)))
print(tuple(r.runner().run(x, chunk_sizes=[3, 0, 9, 100, 1, 143]).shape), tuple(model(x).shape))
try:
    r.runner().run(x, chunk_sizes=[100, 100])
except AssertionError as e:
    print("AssertionError:", e)
```

```
2.9802322387695312e-08
5.960464477539063e-08
(1, 64, 4) (1, 64, 4)
AssertionError: chunk_sizes must sum to the sequence length
```

同一趟裡有空 chunk（`0`）也有 143 幀的 chunk，結果與 offline 相差 `3e-8`；`hops=(1, 4, 12, 64)` 就是 `examples/crnn.py:62` 印出的 `max err over several hops`。

## 4. 練習

**E1.** 用 `batch_size=2` 建 CRNN 的 runner，從 `(2, 1, 256)` 的輸入餵 64 個 4 幀的 chunk，把 state bytes 加總。為什麼和 `report.keeping_bytes` 不同？

<details><summary>參考解答</summary>

實測總量是 `352 = 2 × 176`。每個 state 都有 `'B'` 項，而 `bytes_steady` 代入的是 `example_batch = 1`（`temporal.py:79-94`、`analysis.py:411-412`）；報表是以範例 batch 計，runner 則透過 `concrete_shape(frames, batch_size)` 配置真實的 batch。

```python
x2 = torch.randn(2, 1, 256); run = r.runner(batch_size=2)
for k in range(0, 256, 4):
    run.feed(x2[..., k:k + 4])
print(sum(s.numel() * s.element_size() for s in run.states), r.analysis.keeping_bytes)
```

```
352 176
```
</details>

**E2.** 以每 5 幀串流 `lstm_returns_state_tuple`（`model_zoo/rnn.py:42-52`，回傳 `y * 2, (h, c)`）並 `concat_outputs`。`result.output_time_dims` 是什麼？`h`、`c` 來自哪個 chunk？和 offline 一致嗎？

<details><summary>參考解答</summary>

`output_time_dims == (1, (None, None))`：`y` 沿 dim 1 串接，`h` 與 `c` 取 `outs` 的**最後一個**元素 — `flush()` 的輸出，其 gate 過的 state 等於最後一個真實 chunk 之後的值（`runner.py:142`）。`y (1, 30, 4)`、`h (1, 1, 4)`，三者的 `allclose` 都是 `True`；`outs[0][1][0]`（chunk 0 之後的 `h`）與最終 `h` 不同。

```python
from model_zoo import by_name
from streamization.runner import concat_outputs
e = by_name("lstm_returns_state_tuple"); ml, xl = e.build(), e.example_input()
rl = streamize(ml, xl, time_dim=e.time_dim)
print(rl.output_time_dims)
run = rl.runner(); outs = [run.feed(xl[:, k:k + 5]) for k in range(0, 30, 5)]; outs.append(run.flush())
y, (h, c) = concat_outputs(rl, outs); yo, (ho, co) = ml(xl)
print(tuple(y.shape), tuple(h.shape), torch.allclose(y, yo, atol=1e-6), torch.allclose(h, ho, atol=1e-6), torch.allclose(c, co, atol=1e-6), torch.equal(outs[0][1][0], h))
```

```
(1, (None, None))
(1, 30, 4) (1, 1, 4) True True True False
```
</details>

**E3.** 對第 1 章的兩層 conv 小模型（`Conv1d(1, 4, k=3, p=1) → ReLU → Conv1d(4, 1, k=3, p=1)`），從報表讀出 `receptive_field`、`effective_stride`、`effective_padding`、`lookahead`，並用 google-research 的形式寫出輸出幀 `j` 的輸入區間。

<details><summary>參考解答</summary>

`rf = 5`、`S = 1`、`effective_padding = 2`、`lookahead = 2`（`a = −2`、`b = 2`）。輸出 `j` 讀 `[j·S − padding, j·S − padding + rf − 1] = [j − 2, j + 2]`，與 `[j·S + a, j·S + b]` 是同一個區間。表格另外顯示 `working buffer = 124 bytes (peak at node 'cat_1')` 與 `keeping buffer = 40 bytes`。

```python
import torch.nn as nn
torch.manual_seed(0)
m = nn.Sequential(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1)).eval()
rep = streamize(m, torch.randn(1, 1, 12)).analysis
print(rep.receptive_field, rep.effective_stride, rep.effective_padding, rep.lookahead, rep.keeping_bytes, rep.working_bytes, rep.working_peak_node)
```

```
5.0 1 2 2.0 40 124 cat_1
```
</details>

**E4.** `_LiveTracker` 對 placeholder `s0_c1_fifo` 記到 32 bytes，但這個 state 只有 4 幀、每幀一個 float（16 bytes）。另外 16 bytes 從哪來？峰值仍然是公平的量測嗎？

<details><summary>參考解答</summary>

上次呼叫回傳的 state 是 `narrow_1 = cat.narrow(2, mul, sub_2)` — 8 幀 `cat` buffer（4 幀 FIFO + 4 幀新資料 = 32 B）的 view。Tracker 記的是 `untyped_storage().nbytes()`，也就是這個 view 讓整個 buffer 存活的量，這正是行程真正持有的記憶體。它是公平（雖然保守）的存活記憶體量測；想要剛好 16 B 的部署可以對 state 做 `.clone()`，或跑 README roadmap 裡的靜態 shape graph。
</details>

## 下一章

[第 15 章 — Model zoo 與測試套件](ch15_model_zoo_and_tests_zh.md)：`assert_streams_equal`、閉式解 / autograd 檢查與 fuzzer 如何在 93 個模型上鍛鍊第 7 到 14 章的每一件事。
