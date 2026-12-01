# 第 7 章 — Pipeline 與資料結構

[← 回大綱](table_of_content_zh.md) · English: [ch07_pipeline_and_data_structures.md](ch07_pipeline_and_data_structures.md) · 下一章：[第 8 章 — 時間軸追蹤](ch08_axis_tracking_zh.md)

## 目標

* 逐行讀懂 `streamize()`，知道哪個階段產生哪個物件。
* 認識 `streamization/temporal.py` 的每個 dataclass：`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`、`StreamizeResult`，以及每個欄位之後被哪個模組使用。
* 認識 `errors.py` 的三種例外（exception），以及各由哪個階段丟出。

先備知識：[第 1 章](ch01_overview_zh.md)（pipeline 的各個階段）、[第 2 章](ch02_torch_fx_primer_zh.md)（`Node`、`GraphModule`），以及第 3–6 章的詞彙（`S`、`a`、`b`、lookahead、FIFO、`N(T)`、state）。

本章是整個 Part II 的地圖：第 8–14 章會逐一走進每個階段，本章先說明它們之間傳遞的資料長什麼樣子。第一次讀時，把 §1 與 §2.1 讀懂就夠了；§2.2–2.6 的欄位表可以當成查詢用的參考，後面章節用到某個欄位時再回來看。

## 1. 觀念

### 1.1 一個 dictionary 流過整條 pipeline

整個 library 圍繞著一個 dictionary `infos: {node 名稱: NodeInfo}` 運作：由階段 1 建立，之後每個階段都在同一個 `NodeInfo` 上「就地補充」更多欄位：

```
classify_graph   填入   NodeInfo.spec（一個 TemporalSpec）、time_dim、shape、dtype、batch_dim   （第 8、9 章）
analyze          填入   NodeInfo.S, a, b                                                       （pass 1，第 10 章）
                        NodeInfo.counts, states, needs_sync, sync_surplus, in/out_frames_per_call（pass 2，第 11 章）
build_graphs     讀取   spec.kind / spec.recipe_args / info.states，產生串流 graph                   （第 12、13 章）
Report           填入   NodeInfo.live_bytes_here（working buffer 量測）                          （第 14 章）
```

所以 `NodeInfo` 就是「關於原始 graph 中某個 node 我們知道的一切」，其中的 `TemporalSpec` 是「這個 node 沿時間軸的行為」（它是哪一種 `Kind`、視窗參數是多少）。串流 graph 攜帶的 state tensor 則由另一串 `StateSpec` 描述。最後全部打包成 `streamize` 回傳的 `StreamizeResult`。

### 1.2 十一種 Kind

每個 node 恰好得到一個 `Kind`（`temporal.py:16-26`）。Kind 決定套用哪條 receptive-field 規則（第 3–5、10 章）、哪條幀數規則（第 6、11 章）與哪個 builder 配方（第 12–13 章）：

| `Kind` | 意義 | 範例 op |
|---|---|---|
| `POINTWISE` | 輸出幀 `j` 只依賴輸入幀 `j` | `relu`、作用在 channel 上的 `Linear`、`x + bias` |
| `LAYOUT` | 也是逐幀，但時間軸可能移到另一維 | `transpose`、`view`、`unsqueeze`、RNN 輸出的 `y[0]` |
| `WINDOW` | 滑動視窗 `(k, s, pl, pr)` | `Conv1d`、`MaxPool1d`、`F.pad` |
| `SYNC` | ≥ 2 個帶時間軸的輸入，彼此可能有延遲（第 4 章） | residual 的 `add`、沿 channel 的 `cat` |
| `RNN` | 遞迴；攜帶 hidden state | `nn.GRU`、`nn.LSTM` |
| `SCAN` | 沿時間的累加器：幀 `j` 是 state 加上 `j` 以前的所有輸入 | `torch.cumsum(x, dim=time)`、`streamization.linear_scan` |
| `CONVT` | transposed conv：overlap-add（第 5 章） | `ConvTranspose1d` |
| `UPSAMPLE` | 整數倍 nearest upsample | `nn.Upsample(scale_factor=2)` |
| `CROP_HEAD` | 丟掉開頭 `c` 幀 | `x[..., 2:]` |
| `CROP_TAIL` | 丟掉結尾 `c` 幀 | `x[..., :-2]` |
| `CONST` | 完全沒有時間軸 | `get_attr` 的權重、`x.size(0)` |

### 1.3 兩種「shape 符號」

state 的 shape 以「符號」儲存：`('B', 8, 'T')` 表示「batch、8 個 channel、若干幀」。`'T'` 在需要時被代換成幀數（`init_frames`、`steady_frames`……），`'B'` 被代換成你傳給 `init_state()` 的 batch size。所以一次分析可以服務任何 batch size。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 進入點 | `streamization/__init__.py:20-96` `streamize` | 走完所有階段 |
| Kind | `streamization/temporal.py:16-26` `Kind` | 11 個值 |
| 每個 node 的時間行為 | `temporal.py:30-54` `TemporalSpec` | 由 `registry.py` 的 handler 填入（第 9 章） |
| `k_fwd` | `temporal.py:51-54` | `max(k_eff, s)`；`analysis.py:226` 與 `builder.py:41` 使用 |
| 攜帶的 tensor | `temporal.py:57-107` `StateSpec` | 由 `analysis.py:182-187` `_mk_state` 建立 |
| 每個 node 的紀錄 | `temporal.py:119-161` `NodeInfo` | 在 `axis.py:358-360` 建立 |
| 結果 | `temporal.py:164-207` `StreamizeResult` | `init_state`、`runner` |
| 結果的額外屬性 | `__init__.py:88-91` | `input_shape`、`input_dtype`、`batch_dim`、`output_time_dims` |
| 例外 | `streamization/errors.py:5-42` | 基底 + 3 個子類別，都帶 `(node, reason)` |

### 2.1 逐行讀 `streamize()`

主體是每個階段一行，另加幾行給來自 `torch.export` 與量化的 graph 做準備：

```python
# streamization/__init__.py:61-81
if isinstance(model, torch.export.ExportedProgram):
    model = exported_module(model)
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
    infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)
an = analyze(gm, infos, hop=hop, time_dim=time_dim, int_state=int_state)     # neither runs the model
fwd, fls = build_graphs(gm, an)
```

* 第 61-65 行，階段 0：`ExportedProgram` 先取出它的 module，`nn.Module` 先 trace（第 2 章），已經是 `GraphModule` 就直接用。tracer 就是 `fx.symbolic_trace` 的那一個，只多做三件事（`streamization/tracing.py`）：標記 `+=` 等複合指定（fx 原本會把它們記成普通的 out-of-place op）；在 `baked` 記下「值被 fx 凍結成常數」的 buffer（`-self.slopes`、`float(self.alpha)`）；以及拒絕只由模組狀態算出、又寫回模組狀態的寫入（`self.n += 1`）。fx 會在模型自己的 buffer 上把這種寫入執行一次，而不是記錄下來，所以 tracer 拒絕之前會先把 buffer 的值還原。接著 `normalize_exported` 移除 `torch.export` 在 op 周圍加上的東西 — 執行期的 shape guard、assert node、pytree 輸出 codegen — 其他 graph 則原樣回傳（`docs/pt2e.md`）。死節點此時先留著。
* 第 66-68 行：`out_of_place` 把 in-place 寫入變成資料流（`streamization/inplace.py`）。fx graph 只記錄 op 讀哪個值，不記錄讀哪塊記憶體，所以獨立一行的 `a.add_(1)` 之後，讀 `a` 的 op 仍指向舊 node。這裡用副本把圖跑一次，以 version counter 看出寫入、以共用的 storage 看出別名。之後讀「被寫的同一個 tensor」的 op 改接到那次寫入，寫入本身則不准碰到別人的記憶體：activation 換成 out-of-place 的雙胞胎（`relu_` → `relu`），其他寫入先 `clone` 運算元。輸出若會透過另一個 tensor（view、detach）依賴這次寫入，或寫進有人讀的模組狀態，就指名該寫入並拒絕。別名可能隨尺寸而變（短範例上的兩個 crop 沒有共同的幀），所以結果若依賴別名，會再用更長的序列與更大的 batch 確認一次，這就是傳入 `time_dim`、`batch_dim`、`length_step` 的原因。沒有這類寫入的 graph 原封不動，只多跑一次模型。
* 第 69-71 行：到這裡才刪除 export 留下的死節點：在上一步之前，沒有使用者的寫入看起來就是死節點。
* 第 72-73 行：沿時間的融合 `scaled_dot_product_attention`，若 `attn_mask` 只由序列長度算出、且是同一條有界的 Toeplitz 帶（滑動視窗、相對位置 bias），就改寫成 `window_attention`（`streamization/sdpa_rewrite.py`，第 18 章）。mask 子圖會在幾個探測長度下求值，和後面的階段同理包在 `_buffers_preserved` 裡。這條帶是從 mask 讀出來的值，所以算出 mask 的 tensor 會記進 `baked`。其他 graph 原封不動。
* 第 74 行：沿時間的絕對位置 — `arange(T)` 與切到長度的表（`pe[:T]`）— 改寫成 int64 的幀計數器 `cumsum(ones) - 1`（以 `Kind.SCAN` 串流），以及用它做的 `index_select`（`streamization/positions.py`，第 18 章）。哪一維是時間，由第 8 章的 shape probe 在改寫前的 graph 上判斷。它排在 SDPA 改寫之後，所以用來建 attention mask 的 `arange` 仍會先在那裡被當成帶狀讀取。沒有這類 `arange` / 切片的 graph 原封不動。
* 第 75-77 行：在量化（`convert_pt2e`）的 graph 裡，weight 是 dequantize 過的 int8 常數的 transposed conv，會被改寫成 sub-pixel 形式 — 一個 conv 加上交錯，整數運算相同但沒有 overlap-add（`streamization/rewrite.py`、`docs/pt2e.md`）。重排後的 weight 是副本，所以原本的 weight 會記進 `baked`。float 的 graph 不受影響。
* 第 78 行：下一個階段會把模型跑好幾次（第 8 章的 shape probe）；`_buffers_preserved` 事後把每個 buffer 放回去，所以 graph 裡的量化 observer 不會被 probe 輸入校準。值是還原進同一個 tensor 物件：模型與串流圖共用的正是這些物件。
* 第 79 行，階段 1：找出每個 node 的時間軸，並分類成 `TemporalSpec`，產生 `infos`（第 8、9 章）。
* 第 80 行，階段 2：算出 `S, a, b`、`N(T)`、state（第 10、11 章），結果是一個 `Analysis` 物件。`int_state` 讓由 `dequantize` 餵入的 state 存整數幀（第 11 章）。
* 第 81 行，階段 3：建出 forward 與 flush 兩個 `GraphModule`（第 12、13 章）。它們持有模型自己的參數與 buffer，所以 `streamize` 之後的 `load_state_dict` 會反映到串流。

接著找出 graph 每個「輸出」的時間維。`out_node.args[0]` 可能是一個 tensor、一個 tuple 或更深的巢狀結構，所以用 `tree_map` 走訪它，把每個 `Node` 換成它的 `out_time_dim`，不是 node 的換成 `None`：

```python
# streamization/__init__.py:82-85
x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
t = time_dim + x.dim() if time_dim < 0 else time_dim
out_node = next(n for n in gm.graph.nodes if n.op == "output")
out_tds = tree_map(lambda n: infos[n.name].out_time_dim if isinstance(n, Node) else None, out_node.args[0])
```

CRNN 得到的是整數 `1`；若模型回傳 GRU 的 `(y, h)`，則是 `(1, None)`（最終 hidden state 沒有時間軸，練習 E2）。runner 的 `concat_outputs`（`runner.py:133-145`，第 14 章）用這棵樹決定每個輸出沿哪一維把各次呼叫的結果串接起來；`None` 的項目則只保留最後一次呼叫的值。

最後組裝結果。它分兩步：報表 `Report.from_analysis(an, res)` 會實際跑串流 graph 來量 working buffer（第 6、14 章），所以需要一個已經建好的結果物件 — 因此先用 `analysis=None` 建出 `res`，最後再補上報表：

```python
# streamization/__init__.py:86-96
res = StreamizeResult(forward_gm=fwd, flush_gm=fls, state_specs=an.state_specs, hop=an.hop, min_hop=an.min_hop,
                      analysis=None, example_batch=an.example_batch, time_dim=t)
res.input_shape = tuple(x.shape)
res.input_dtype = x.dtype
res.batch_dim = infos[an.input_name].batch_dim
res.output_time_dims = out_tds
sources = {id(v): (node, v) for node, v in baked + an.baked}
res.baked = [(node, v, v.detach().clone()) for node, v in sources.values()]
with _buffers_preserved(gm):
    res.analysis = Report.from_analysis(an, res)
return res
```

`input_shape`、`input_dtype`、`batch_dim` 是之後建立「空 chunk」與「測試用 chunk」時需要的：`StreamRunner.flush()` 沒拿到最後一個 chunk 時，用它們建一個長度 0 的輸入（`runner.py:12-19`）；`measure_working_buffer` 用它們建一個 hop 長度的隨機輸入（`report.py:44-46`）。

### 2.2 `TemporalSpec`（`temporal.py:30-54`）

```python
# streamization/temporal.py:34-49
kind: Kind
time_dim: Optional[int] = None   # normalised time dim of the (first) input; None for CONST
k_eff: int = 1                   # dilation*(k-1)+1
s: int = 1                       # stride along time
pl: int = 0                      # left padding along time
pr: int = 0                      # right padding along time
pad_value: float = 0.0           # 0 for conv/avgpool/pad, -inf for maxpool
f: int = 1                       # upsample factor along time
p: int = 0                       # ConvTranspose padding along time
op: int = 0                      # ConvTranspose output_padding along time
crop: int = 0                    # CROP_HEAD / CROP_TAIL amount
kernel_index: Optional[int] = None   # which entry of (kH, kW) is the time entry (2d ops)
batch_first: Optional[bool] = None   # RNN family
out_time_dim: Optional[int] = None   # time dim of the output (LAYOUT may move it)
recipe_args: Optional[dict] = None   # {"type": <which recipe>, **its args}; see registry/recipes/emit.py
extra: dict = field(default_factory=dict)
```

逐欄說明：

* `time_dim` 是 *輸入* tensor 的時間維，`out_time_dim` 是 *輸出* 的。兩者只在 `LAYOUT` node 不同（CRNN 的 `transpose`：2 → 1）；`CONST` 兩者皆為 `None`。
* `k_eff, s, pl, pr, pad_value` 是第 3、6 章的視窗參數，只有 `WINDOW` 用。`k_eff = d·(k − 1) + 1` 已把 dilation 折進去；原始的 `k`、`d` 另外保存在 `extra["k"]`、`extra["d"]`。
* `f`（`UPSAMPLE`）、`p`、`op`（`CONVT`）、`crop`（`CROP_*`）是其他 Kind 各自的參數（第 5 章）。
* `kernel_index` 指出 2-D op 的哪個空間項是時間（0 = H，1 = W）；builder 需要它把 padding tuple 裡正確的那一項歸零（`registry/recipes/emit.py:70` `EmitCtx.ki`；第 12 章 §1.7）。
* `batch_first` 只有 RNN 用：輸入是 `(B, T, C)` 還是 `(T, B, C)`。
* `recipe_args` 是 handler 留給 emit 階段的一張便條（例如 `{"type": "conv_module", "nd": 1, "target": "c1"}`）：`"type"` 說該由哪個 recipe 接手，其餘的鍵就是那個 recipe 要用的參數。registry 決定「這個 op 是什麼」，recipe 看 `recipe_args` 決定「怎麼重新發出它」（第 9 章 §2.11）。
* `extra` 是一袋各階段之間傳遞的旗標，下面的表列出整個 code base 用到的鍵。很多鍵在後面的章節才會用到，現在只需要知道它們存在：

| 鍵 | 設定處 | 讀取處 | 意義 |
|---|---|---|---|
| `placeholder` | `registry/core.py:137` | `axis.py:236`、`analysis.py:114, 195, 386` | 這是 graph 的輸入；`S = 1, a = b = 0` |
| `output` | `registry/handlers/pointwise.py:338` | `axis.py:230`、`analysis.py:112, 193` | 這是 `output` node；每個分析 pass 都跳過它 |
| `outputs` | `registry/handlers/recurrent.py:38`（RNN） | `registry/handlers/context.py:46`, `registry/handlers/shape.py:25`、`axis.py:235, 341`、`analysis.py:120` | 回傳 tuple 的 node：每個元素的時間維，如 GRU 的 `[1, None]` |
| `final_state_outputs`、`final_state` | `registry/handlers/recurrent.py:38`, `registry/handlers/shape.py:32, 36` | `axis.py:342` | RNN 的最終 hidden state：只能被當成 graph 的輸出回傳，不能再被別的 op 使用（第 8 章） |
| `dyn_time` | `registry/handlers/shape.py:42, 44, 132, 140, 156` | `axis.py:332`、`registry/handlers/shape.py:44, 140` | 一個等於（每次呼叫都會變的）時間長度的 Python int，例如 `x.size(-1)`（第 8 章） |
| `shape_of`、`rank` | `registry/handlers/shape.py:111, 132` | `registry/handlers/shape.py:40-42` | `x.shape` / `x.size()` 回傳的 tuple：哪一項是時間 |
| `rewrite_time_size` | `registry/handlers/shape.py:243`（`view` / `reshape`） | `builder.py:214` | shape 的時間項要改寫成實際長度（第 12 章 §1.5） |
| `rest_index` | `registry/handlers/shape.py:97, 101` | `builder.py:508` | 像 `x[:, :1, 1:]` 這種 crop 中，非時間維那部分的索引 |
| `runs` | `axis.py:355` | `registry/handlers/context.py:54`、`analysis.py:266` | 這個 node 在第 8 章三次 `ShapeProp` 中量到的 shape |
| `time_inputs` | `registry/handlers/helpers.py:77`, `registry/handlers/pointwise.py:135` | （報表 / 除錯） | 帶時間軸的輸入 `[(名稱, 時間維)]` |
| `k`、`d` | `registry/handlers/window.py:18-19`、`registry/handlers/resample.py:16-17` | （報表 / 除錯） | 原始 kernel 大小與 dilation |
| `h0`、`h0_value` | `registry/handlers/recurrent.py:37`、`analysis.py:362` | `analysis.py:295-301` | RNN 的常數初始 state：`get_attr` node，以及從模型取出的 tensor（練習 E3） |

`k_fwd` 是 `TemporalSpec` 唯一的衍生屬性：

```python
# streamization/temporal.py:51-54
@property
def k_fwd(self) -> int:
    """Kernel used for counting emitted frames in forward calls (prevents over-consumption when k < s)."""
    return max(self.k_eff, self.s)
```

第 6 章練習 E3 說明了原因：kernel 比 stride 小時（例如 `MaxPool1d(2, stride=3)`），每吐一個輸出要消耗 `s = 3` 幀；如果湊到 2 幀就吐，接下來就得丟掉一個還沒到的幀。所以 forward 以 `k_fwd = 3` 計數，等整個 stride 格子到齊才吐；flush 時才改用真正的 `k_eff`。用 `analyze` 看這個 pool 的 `N(T)`：

```python
from streamization.analysis import analyze
gmp, infp = classify(nn.Sequential(nn.MaxPool1d(2, stride=3)), torch.randn(1, 1, 30))
print(analyze(gmp, infp).infos["_0"].counts[:8].tolist())
```

```
[0, 0, 0, 1, 1, 1, 2, 2]
```

第一幀在 `T = 3` 才出現，而不是 `T = 2`。（這段程式碼要在 §3 開頭的 import 之後執行。）

### 2.3 `StateSpec`（`temporal.py:57-107`）

```python
# streamization/temporal.py:61-73
name: str
owner: str                        # original node name
role: str                         # fifo | sync | tail | drop | hold | h | c
time_dim: Optional[int]           # None for RNN h/c
shape: tuple                      # example shape with 'B' for batch and 'T' for the time entry
dtype: torch.dtype
init_frames: int = 0
init_value: float = 0.0
steady_frames: int = 0
max_frames: int = 0
frame_numel: int = 0              # numel of one time frame (example batch)
init_tensor: Optional[torch.Tensor] = None   # fully specified initial value (RNN h0 constants)
example_batch: Optional[int] = None
```

`owner` 是擁有這個 state 的原始 node；`init_frames / steady_frames / max_frames` 是第 6 章的三個大小；`frame_numel` 是一幀有幾個元素（用範例的 batch size 算）。`role` 有七種：

| role | 所屬 Kind | 內容 |
|---|---|---|
| `fifo` | `WINDOW` | 過去的輸入幀（初始內容 = left padding，值為 `pad_value`） |
| `sync` | `SYNC` | delay line：某分支「太早到」的幀（第 4 章） |
| `tail` | `CONVT` | overlap-add 還沒完成的尾巴（`tau = max(k_eff − s, 0)` 幀，第 5 章） |
| `drop` | `CONVT`、`CROP_HEAD` | 一個 `int8` 的假 tensor，它的「長度」記錄還要丟掉幾幀 |
| `hold` | `CONVT`、`CROP_TAIL` | 扣住的幀，直到確定它們不是結尾要被丟掉的那幾幀 |
| `h`、`c` | `RNN` | hidden state（LSTM 還有 cell state）；`time_dim = None`，shape 固定 |

大小的屬性：

```python
# streamization/temporal.py:88-94
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()
```

帶時間軸的 state：bytes = 幀數 × `frame_numel` × 每個元素的 bytes（`itemsize`）；RNN state（`time_dim = None`）則由 `_fixed_bytes` 把 `shape` 裡的數字相乘，`'B'` 代入範例的 batch size。`concrete_shape(frames, batch_size)`（`wrappers.py:82-91`）同時代入 `'T'` 與 `'B'` 兩種符號，`init_state()` 就是呼叫它。

### 2.4 `NodeInfo`（`temporal.py:119-161`）

```python
# streamization/temporal.py:123-141
name: str
op: str
target: str
time_dim: Optional[int]
shape: Optional[tuple]
dtype: Optional[torch.dtype]
spec: Optional[TemporalSpec]
batch_dim: Optional[int] = None
S: Optional[Fraction] = None          # net-input frames per output frame
a: Optional[Fraction] = None          # RF start offset (net-input frames), -inf for RNN
b: Optional[Fraction] = None          # RF end offset
counts: Optional[Any] = None          # np.ndarray N(T)
in_frames_per_call: Optional[Fraction] = None
out_frames_per_call: Optional[Fraction] = None
needs_sync: bool = False
sync_surplus: dict = field(default_factory=dict)
states: list = field(default_factory=list)
out_bytes_per_call: int = 0
live_bytes_here: int = 0
```

* 前八個欄位由階段 1 填入：node 的名稱、`op`、`target`（第 2 章）、時間維、第 8 章量到的 shape 與 dtype、`TemporalSpec`、batch 維。
* `S, a, b` 是 `Fraction`（第 5 章）；經過 RNN 之後 `a` 是 `-inf`（float）。報表的衍生欄位就是 `NodeInfo` 上的屬性：`rate = 1/S`、`rf = b − a + 1`（或 `inf`）、`lookahead = max(b, 0)`（`:135-149`）。
* `counts` 是第 6 章的 `N(T)` 陣列；`in_frames_per_call` / `out_frames_per_call` 是 steady state 每次呼叫的輸入 / 輸出幀數（`hop / S`，第 5 章）。
* `needs_sync` 與 `sync_surplus` 是第 4 章合流點的資訊；`states` 是這個 node 擁有的 `StateSpec` 子清單（`analysis.py:290`）。
* `live_bytes_here` 是唯一在分析「之後」才寫入的欄位：報表量 working buffer 時，把每個原始 node 的峰值寫回來（`report.py:109`）。

### 2.5 `StreamizeResult`（`temporal.py:164-207`）

`streamize` 回傳的物件：`forward_gm`、`flush_gm`、`state_specs`、`hop`、`min_hop`、報表 `analysis`，以及兩個方法。`init_state` 建立第一次呼叫前的 state：

```python
# streamization/temporal.py:188-203
def init_state(self, batch_size: Optional[int] = None, device=None, dtype=None) -> list:
    self.check_baked()
    bs = batch_size if batch_size is not None else self.example_batch
    out = []
    for spec in self.state_specs:
        if spec.init_tensor is not None:
            t = spec.init_tensor.detach().clone()      # the model's own h0, read when the stream starts
        else:
            shape = spec.concrete_shape(spec.init_frames, bs)
            t = torch.full(shape, spec.init_value, dtype=spec.dtype)
        if device is not None:
            t = t.to(device)
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        out.append(t)
    return out
```

每個 state 一開始是 `init_frames` 幀、填滿 `init_value` — conv 的 0 left padding、max-pool 的 `-inf`、空的 delay line — 除非它是帶常數 `h0` 的 RNN state，這時直接複製儲存的 tensor（所以 batch size 就固定了；練習 E3、README「Notes / limitations」）。另一個方法 `runner()` 把結果包成 `StreamRunner`（第 14 章）。

### 2.6 `errors.py`

`StreamizationError` 的四個子類別都帶 `(node, reason)`，格式化為 `node 'x': reason`：

| 例外 | 意義 | 丟出處 |
|---|---|---|
| `UnsupportedOpError` | 這個 op 無法沿時間串流 | registry 的 handler（`registry.py`，共 50 處）、`axis.py:339, 343`（動態長度 / 最終 state 的規則）、`analysis.py:154, 289`、`builder.py:184, 189, 323`, `registry/recipes/emit.py:155`, `registry/recipes/builtin.py:54`（大多是防禦性檢查） |
| `AxisTrackingError` | 時間軸無法追蹤過某個 node | `axis.py:41`（模型在第二個長度或 batch + 1 時跑不動）、`:92, 97`（rank 改變 / 多維同時變動）、`:228, 235, 255`（`_check` 一致性檢查）、`registry/handlers/helpers.py:58, 63, 87`, `registry/handlers/shape.py:92`, `registry/handlers/pointwise.py:131`（時間軸遺失）；`axis.py:181` 把它轉丟出去 |
| `AlignmentError` | 多輸入 node 的輸入 `S` 不同（第 4 章） | 只有 `analysis.py:127` |
| `StaleResultError` | 值已經算進結果的 tensor，在 `streamize` 之後被改動 | `temporal.py:176-186` 的 `check_baked`，由 `init_state` 呼叫 |

## 3. 手算範例：CRNN 的資料結構

`tests/helpers.py` 的 `classify(module, x)` 只做 `symbolic_trace` 加 `classify_graph`，也就是只跑到階段 1：

```python
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import torch, torch.nn as nn, torch.nn.functional as F
from streamization import streamize
from helpers import classify
from crnn import CRNN
torch.manual_seed(0)
m = CRNN().eval(); x = torch.randn(1, 1, 256)
gm, infos = classify(m, x)
for n in ("x", "c1", "add", "pool", "gru", "getitem", "fc"):
    i, s = infos[n], infos[n].spec
    print(f"{n:8s} op={i.op:14s} time_dim={i.time_dim} out_time_dim={i.out_time_dim} shape={i.shape} kind={s.kind.value:9s} "
          f"k_eff={s.k_eff} s={s.s} pl={s.pl} pr={s.pr} pad_value={s.pad_value} S={i.S} extra_keys={sorted(k for k in s.extra if k != 'runs')}")
```

```
x        op=placeholder    time_dim=2 out_time_dim=2 shape=(1, 1, 256) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['placeholder']
c1       op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=window    k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 S=None extra_keys=['d', 'k']
add      op=call_function  time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=sync      k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
pool     op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 64) kind=window    k_eff=2 s=2 pl=0 pr=0 pad_value=-inf S=None extra_keys=['d', 'k']
gru      op=call_module    time_dim=1 out_time_dim=1 shape=((1, 64, 16), (1, 1, 16)) kind=rnn       k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['final_state_outputs', 'h0', 'outputs']
getitem  op=call_function  time_dim=1 out_time_dim=1 shape=(1, 64, 16) kind=layout    k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=[]
fc       op=call_module    time_dim=1 out_time_dim=1 shape=(1, 64, 4) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
```

階段 1 之後 `spec` 已經填好，但 `S` 仍是 `None`（那是階段 2 的工作）。注意：`gru.shape` 是「shape 的 tuple」（它的結果是 `(y, h)`），它的 `extra` 帶著 `outputs` 與 `final_state_outputs`；`getitem`（`y, _ = self.gru(...)` 裡的 `y`）是時間在第 1 維的 `LAYOUT`；`pool` 的 `pad_value = -inf`。

接著跑完整 pipeline，看同樣的 node。`r.analysis` 是報表，`r.analysis.analysis` 才是 `Analysis`：

```python
r = streamize(gm, x)
an = r.analysis.analysis
for n in ("x", "c1", "add", "pool", "gru", "fc"):
    i = an.infos[n]
    print(f"{n:6s} S={i.S} a={i.a} b={i.b} rate={i.rate} rf={i.rf} lookahead={i.lookahead} in/call={i.in_frames_per_call} "
          f"out/call={i.out_frames_per_call} needs_sync={i.needs_sync} states={[s.name for s in i.states]} live={i.live_bytes_here}")
```

```
x      S=1 a=0 b=0 rate=1 rf=1.0 lookahead=0.0 in/call=4 out/call=4 needs_sync=False states=[] live=0
c1     S=2 a=-2 b=2 rate=1/2 rf=5.0 lookahead=2.0 in/call=4 out/call=2 needs_sync=False states=['s0_c1_fifo'] live=416
add    S=2 a=-4 b=4 rate=1/2 rf=9.0 lookahead=4.0 in/call=2 out/call=2 needs_sync=True states=['s2_add_sync_relu'] live=544
pool   S=4 a=-4 b=6 rate=1/4 rf=11.0 lookahead=6.0 in/call=2 out/call=1 needs_sync=False states=['s3_pool_fifo'] live=480
gru    S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=['s4_gru_h'] live=512
fc     S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=[] live=400
```

每個 state 的 `StateSpec`，以及 batch size 3 的初始 state：

```python
for s in r.state_specs:
    print(f"{s.name:18s} owner={s.owner:5s} role={s.role:4s} time_dim={s.time_dim} shape={s.shape} init={s.init_frames} "
          f"init_value={s.init_value} steady={s.steady_frames} max={s.max_frames} frame_numel={s.frame_numel} "
          f"bytes_steady={s.bytes_steady} bytes_max={s.bytes_max}")
for s, t in zip(r.state_specs, r.init_state(3)):
    print(f"{s.name:18s} {tuple(t.shape)} {t.dtype}")
```

```
s0_c1_fifo         owner=c1    role=fifo time_dim=2 shape=('B', 1, 'T') init=2 init_value=0.0 steady=4 max=4 frame_numel=1 bytes_steady=16 bytes_max=16
s1_c2_fifo         owner=c2    role=fifo time_dim=2 shape=('B', 8, 'T') init=1 init_value=0.0 steady=2 max=2 frame_numel=8 bytes_steady=64 bytes_max=64
s2_add_sync_relu   owner=add   role=sync time_dim=2 shape=('B', 8, 'T') init=0 init_value=0.0 steady=1 max=1 frame_numel=8 bytes_steady=32 bytes_max=32
s3_pool_fifo       owner=pool  role=fifo time_dim=2 shape=('B', 8, 'T') init=0 init_value=-inf steady=0 max=1 frame_numel=8 bytes_steady=0 bytes_max=32
s4_gru_h           owner=gru   role=h    time_dim=None shape=(1, 'B', 16) init=0 init_value=0.0 steady=0 max=0 frame_numel=0 bytes_steady=64 bytes_max=64
s0_c1_fifo         (3, 1, 2) torch.float32
s1_c2_fifo         (3, 8, 1) torch.float32
s2_add_sync_relu   (3, 8, 0) torch.float32
s3_pool_fifo       (3, 8, 0) torch.float32
s4_gru_h           (1, 3, 16) torch.float32
```

第 1 章報表的每個數字都是這裡的某個欄位：`state_frames` 欄是該 node 帶時間軸 state 的 `steady_frames` 總和（RNN state 則顯示 `fixed`），`keeping_bytes` 欄是 `bytes_steady` 的總和（`report.py:166-167`）；摘要的 `keeping buffer = 176 bytes (steady), 208 (max)` 就是 `16+64+32+0+64` 與 `16+64+32+32+64`。`init_state(3)` 把每個 `'B'` 換成 3、每個 `'T'` 換成 `init_frames`：`c1` 的 FIFO 以 2 幀 0 padding 開始，`c2` 的是 1 幀，delay line 與 pool 的 FIFO 從空的開始，GRU state 是 `(num_layers = 1, B, 16)` 的 0。

結果物件上的其他屬性：

```python
print("hop", r.hop, "min_hop", r.min_hop, "example_batch", r.example_batch, "time_dim", r.time_dim)
print("input_shape", r.input_shape, "input_dtype", r.input_dtype, "batch_dim", r.batch_dim, "output_time_dims", r.output_time_dims)
```

```
hop 4 min_hop 4 example_batch 1 time_dim 2
input_shape (1, 1, 256) input_dtype torch.float32 batch_dim 0 output_time_dims 1
```

最後是三種例外各一個例子。`AlignmentError` 正常情況下碰不到（`S` 不同必然長度不同，會先在階段 1 被擋下，第 4 章），所以這裡在階段 1 之後故意竄改一個 conv 的 stride，再直接呼叫 `analyze`：

```python
from streamization import StreamizationError
from streamization.analysis import analyze
class Soft(nn.Module):
    def forward(self, x): return F.softmax(x, dim=-1)
class Flat(nn.Module):
    def forward(self, x): return x.flatten(1)
for M in (Soft, Flat):
    try: streamize(M(), torch.randn(1, 2, 20))
    except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
class Res(nn.Module):
    def __init__(self): super().__init__(); self.c = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x): return self.c(x) + x
gm2, infos2 = classify(Res(), torch.randn(1, 2, 20))
infos2["c"].spec.s = 2
try: analyze(gm2, infos2)
except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
```

```
UnsupportedOpError | node = softmax | reason = operates along the time axis (not streamable)
AxisTrackingError | node = flatten | reason = time length 20 -> 40 does not match the layout rule (expected 20)
AlignmentError | node = add | reason = inputs have different frame rates (c: S=2, x: S=1)
```

`softmax` 沿時間軸正規化，每個輸出都依賴整段序列，registry 直接拒絕；`flatten` 把時間軸和 channel 合併了，第 8 章的一致性檢查抓到它（練習 E4）。

## 4. 練習

**E1.** `s3_pool_fifo` 是 `init=0, steady=0, max=1`，且 `init_value=-inf`。請由 `pool` 的 `TemporalSpec`（`k_eff=2, s=2, pl=0, pad_value=-inf`）解釋這四個數字。

<details><summary>參考解答</summary>

`init_frames = pl = 0`（`analysis.py:222-223` 把 `spec.pl` 當成 `init_frames` 傳入），而初始值是該層的 `pad_value`，max-pooling 是 `-inf`。第 6 章 §3.3 算過：pool 的 FIFO 是它的輸入幀數除以 2 的餘數，在 `T ≡ 1, 2 (mod 4)` 時是 1 幀、在 `T ≡ 3, 0` 時是 0 幀。以 hop 4 餵時每次呼叫都停在 `T = 4m`，所以 `steady = 0`；但模擬中出現過 1 幀，所以 `max = 1` — 這也是 keeping bytes 的最大值比 steady 多 32 bytes 的原因。
</details>

**E2.** 某模型回傳 `y, h = self.gru(x)`（兩者都回傳）。`result.output_time_dims` 是什麼？`concat_outputs` 對第二項做什麼？用 `streamize(M(), torch.randn(2, 20, 3), time_dim=1)` 驗證。

<details><summary>參考解答</summary>

`(1, None)`：`__init__.py:85` 的 `tree_map` 把 `y` 的 `getitem` node 換成它的 `out_time_dim` 1，把 `h` 的 `getitem_1` node（一個帶 `extra["final_state"]` 的 `CONST`）換成 `None`。`concat_outputs`（`runner.py:139-144`）沿第 1 維串接各次呼叫的 `y`，而 `h` 只保留最後一次呼叫的值（`items[-1]`）— 正好就是 offline 的最終 state。
</details>

**E3.** 給一個帶常數初始 state 的模型：`self.g(x, self.h0)`，`h0 = nn.Parameter(torch.randn(1, 2, 4))`，然後呼叫 `result.init_state(5)`。state 的 shape 是什麼？哪個 `StateSpec` 欄位解釋了它？

<details><summary>參考解答</summary>

`(1, 2, 4)` — batch size 5 被忽略。`init_state`（`temporal.py:193-194`）在 `spec.init_tensor` 有值時直接複製它，而 `analysis.py:282, 287` 從 `extra["h0_value"]`（在 `analysis.py:362` 從模型取出的 `get_attr` tensor）設定它。這就是 README roadmap 記載的限制：模型帶常數 `h0` 時，`init_state` 不能換 batch size。
</details>

**E4.** 對 `(B, C, T)` 輸入做 `x.flatten(1)`，是哪個階段、哪個函式、哪一行拒絕它？為什麼訊息是「time length 20 -> 40 does not match the layout rule」而不是「time axis entangled」？

<details><summary>參考解答</summary>

階段 1，`axis.py` 的 `_check` 第 255 行。`x.flatten(1)` 把 `(1, 2, 20)` 變成 `(1, 40)`、`(1, 2, 40)` 變成 `(1, 80)`：只有一維隨長度改變，所以找時間軸的步驟很順利地把第 1 維當成「時間」，不會出現多維同時變動的錯誤。registry 把 `flatten` 分類為 `LAYOUT`，而 `LAYOUT` 的長度規則（`_expected_out_len`，`axis.py:213-214`）是輸出長度等於輸入長度；`20 → 40` 違反它，所以一致性檢查抓到了被合併的軸。第 8 章會詳細講這些檢查。
</details>

## 下一章

[第 8 章 — 時間軸追蹤](ch08_axis_tracking_zh.md)：`classify_graph` 如何靠跑三次 `ShapeProp` 找出每個 node 的時間維，以及在接受 handler 的 `TemporalSpec` 之前套用的每一條一致性規則。
