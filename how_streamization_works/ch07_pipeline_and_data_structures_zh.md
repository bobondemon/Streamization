# 第 7 章 — Pipeline 與資料結構

[← 回大綱](table_of_content_zh.md) · English: [ch07_pipeline_and_data_structures.md](ch07_pipeline_and_data_structures.md) · 下一章：[第 8 章 — 時間軸追蹤](ch08_axis_tracking_zh.md)

## 目標

* 逐行讀懂 `streamize()`，知道哪個階段產生哪個物件。
* 逐欄認識 `streamization/temporal.py` 的每個 dataclass：`Kind`、`TemporalSpec`、`StateSpec`、`NodeInfo`、
  `StreamizeResult`，以及每個欄位之後被哪個模組使用。
* 認識 `errors.py` 的三種例外（exception），以及各由哪個階段丟出。

先備知識：[第 1 章](ch01_overview_zh.md)（六個階段）、[第 2 章](ch02_torch_fx_primer_zh.md)（`Node`、`GraphModule`），
以及第 3–6 章的詞彙（`S`、`a`、`b`、lookahead、FIFO、`N(T)`）。本章是地圖；第 8–14 章才是實地。

## 1. 觀念

### 1.1 一個 dictionary 流過整條 pipeline

整個 library 圍繞著一個 dictionary `infos: {node_name: NodeInfo}` 運作：由階段 1 建立，之後每個階段都
「就地補充」它：

```
classify_graph   填入   NodeInfo.spec（一個 TemporalSpec）、time_dim、shape、dtype、batch_dim
analyze          填入   NodeInfo.S, a, b            （pass 1，第 10 章）
                         NodeInfo.counts, states, needs_sync, sync_surplus, in/out_frames_per_call（pass 2，第 11 章）
build_graphs     讀取   spec.kind / spec.compute / info.states  來產生串流 graph（第 12–13 章）
Report           填入   NodeInfo.live_bytes_here     （working buffer 量測，第 14 章）
```

所以 `NodeInfo` 就是「關於原始 graph 中某個 node 我們知道的一切」，而其中的 `TemporalSpec` 是「這個 node 沿時間軸的
行為」。串流 graph 攜帶的 tensor 則由一串平行的 `StateSpec` 描述，最後全部打包成 `StreamizeResult`。

### 1.2 十種 Kind

每個 node 恰好得到一個 `Kind`（`temporal.py:14-24`）。Kind 決定套用哪條 receptive-field 規則（第 10 章）、哪條
幀數規則（第 11 章）與哪個 builder 配方（第 12–13 章）：

| `Kind` | 意義 | 範例 op |
|---|---|---|
| `POINTWISE` | 輸出幀 `j` 只依賴輸入幀 `j` | `relu`、作用在 channel 上的 `Linear`、`x + bias` |
| `LAYOUT` | pointwise，但時間軸可能移到另一維 | `transpose`、`view`、`unsqueeze`、RNN 的 `y[0]` |
| `WINDOW` | 滑動視窗 `(k, s, pl, pr)` | `Conv1d`、`MaxPool1d`、`F.pad` |
| `SYNC` | ≥ 2 個帶時間軸的輸入，彼此可能有延遲 | residual 的 `add`、沿 channel 的 `cat` |
| `RNN` | 遞迴；攜帶 hidden state | `nn.GRU`、`nn.LSTM` |
| `CONVT` | transposed conv：overlap-add | `ConvTranspose1d` |
| `UPSAMPLE` | 整數倍 nearest upsample | `nn.Upsample(scale_factor=2)` |
| `CROP_HEAD` | 丟掉開頭 `c` 幀 | `x[..., 2:]` |
| `CROP_TAIL` | 丟掉結尾 `c` 幀 | `x[..., :-2]` |
| `CONST` | 完全沒有時間軸 | `get_attr` 的權重、`x.size(0)` |

### 1.3 兩種「shape 符號」

State 的 shape 以「符號」儲存：`('B', 8, 'T')` 表示「batch、8 個 channel、若干幀」。`'T'` 會被幀數
（`init_frames`、`steady_frames`……）取代，`'B'` 則被你傳給 `init_state()` 的 batch size 取代。這就是一次分析
可以服務任何 batch size 的原因。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 進入點 | `streamization/__init__.py:15-42` `streamize` | 16 行走完六個階段 |
| Kind | `streamization/temporal.py:14-24` `Kind` | 10 個值 |
| 每個 node 的時間行為 | `temporal.py:27-51` `TemporalSpec` | 由 `registry.py` 的 handler 填入 |
| `k_fwd` | `temporal.py:48-51` | `max(k_eff, s)`；`analysis.py:218` 與 `builder.py:367` 使用 |
| 攜帶的 tensor | `temporal.py:54-104` `StateSpec` | 由 `analysis.py:181-186` `_mk_state` 建立 |
| 每個 node 的紀錄 | `temporal.py:107-149` `NodeInfo` | 在 `axis.py:302-304` 建立 |
| 結果 | `temporal.py:152-181` `StreamizeResult` | `init_state`、`runner` |
| 結果的額外屬性 | `__init__.py:37-40` | `input_shape`、`input_dtype`、`batch_dim`、`output_time_dims` |
| 例外 | `streamization/errors.py:5-33` | 基底 + 3 個子類別，都帶 `(node, reason)` |

### 2.1 逐行讀 `streamize()`

```python
# streamization/__init__.py:27-30
gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)      # 階段 0：trace
infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)       # 階段 1：axis + registry（第 8、9 章）
an = analyze(gm, infos, hop=hop, time_dim=time_dim)                               # 階段 2：S,a,b / counts / states（第 10、11 章）
fwd, fls = build_graphs(gm, an)                                                   # 階段 3：兩個 GraphModule（第 12、13 章）
```

第 31–34 行找出 graph 每個「輸出」的時間維。`out_node.args[0]` 可能是一個 tensor、一個 tuple 或巢狀結構，
所以用 `tree_map` 走訪它，把每個 `Node` 換成其 `out_time_dim`（非 node 換成 `None`）：

```python
# streamization/__init__.py:31-34
x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
t = time_dim + x.dim() if time_dim < 0 else time_dim
out_node = next(n for n in gm.graph.nodes if n.op == "output")
out_tds = tree_map(lambda n: infos[n.name].out_time_dim if isinstance(n, Node) else None, out_node.args[0])
```

CRNN 得到的是純整數 `1`；若模型回傳 GRU 的 `(y, h)`，則是 `(1, None)`（final hidden state 沒有時間軸）。
`runner.concat_outputs`（`runner.py:64-76`）正是用這棵樹決定每個輸出沿哪一維串接，並對 `None` 的項目只保留
「最後一個」chunk 的值。

第 35–41 行組裝結果。注意它分兩步：`Report.from_analysis(an, res)` 需要結果物件（它會跑串流 graph 來量
working buffer，第 14 章），所以先傳 `analysis=None`，之後再補上：

```python
# streamization/__init__.py:35-41
res = StreamizeResult(forward_gm=fwd, flush_gm=fls, state_specs=an.state_specs, hop=an.hop, min_hop=an.min_hop,
                      analysis=None, example_batch=an.example_batch, time_dim=t)
res.input_shape = tuple(x.shape)
res.input_dtype = x.dtype
res.batch_dim = infos[an.input_name].batch_dim
res.output_time_dims = out_tds
res.analysis = Report.from_analysis(an, res)
```

`input_shape` / `input_dtype` / `batch_dim` 是 `StreamRunner` 為 `flush()` 建立空的最後一個 chunk 所需
（`runner.py:15-19`），也是 `measure_working_buffer` 建立 steady-state chunk 所需（`report.py:44-46`）。

### 2.2 `TemporalSpec`（`temporal.py:27-51`）

```python
# streamization/temporal.py:31-46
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
compute: Any = None              # builder hint: how to emit the op with time padding zeroed
extra: dict = field(default_factory=dict)
```

逐欄說明：

* `time_dim` 是「輸入」tensor 的時間維，`out_time_dim` 是輸出的。兩者只在 `LAYOUT` node 不同（CRNN 的
  `transpose`：2 → 1），`CONST` 則兩者皆為 `None`。
* `k_eff, s, pl, pr, pad_value` 是第 3 章的視窗參數（只有 `WINDOW` 用）。`k_eff = d(k−1)+1` 已把 dilation 折進去；
  原始的 `k`、`d` 保存在 `extra["k"]`、`extra["d"]`。
* `f`（`UPSAMPLE`）、`p`、`op`（`CONVT`）、`crop`（`CROP_*`）是其他 Kind 的單一數值參數。
* `kernel_index` 指出 2-D op 的哪個空間項是時間（0 = H，1 = W）；builder 需要它把 padding tuple 的正確項歸零
  （`builder.py:380`、`:479`）。
* `compute` 是 builder 讀的小 dict（`{"type": "conv_module", "nd": 1, "target": "c1"}` 等）。registry 決定
  「這個 op 是什麼」；builder 決定「怎麼重新發出它」。
* `extra` 是一袋旗標；整個 code base 用到的鍵如下：

| 鍵 | 設定處 | 讀取處 | 意義 |
|---|---|---|---|
| `placeholder` | `registry.py:942` | `axis.py:238`、`analysis.py:113,194,292` | graph 的輸入；`S=1, a=b=0` |
| `output` | `registry.py:743` | `axis.py:232`、`analysis.py:111,192` | `output` node；每個 pass 都跳過 |
| `outputs` | `registry.py:485`（RNN） | `registry.py:59,503`、`axis.py:234,288` | tuple 結果的時間維樹，如 `[1, None]` |
| `final_state_outputs`、`final_state` | `registry.py:486,510,514` | `axis.py:289` | RNN 的 final `h`；只有 `output` 能消費 |
| `dyn_time` | `registry.py:521,523,605,613,884` | `axis.py:279` | 等於（動態）時間長度的 Python int |
| `shape_of`、`rank` | `registry.py:590,604` | `registry.py:518-520` | `x.shape` / `x.size()` tuple：哪一項是時間 |
| `rewrite_time_size` | `registry.py:618`（`view`/`reshape`） | `builder.py:308` | 把 shape 的時間項改寫成 `x.size(t)` |
| `rest_index` | `registry.py:575,579` | `builder.py:571` | `x[:, :1, 1:]` 中非時間的索引部分 |
| `runs` | `axis.py:299` | `registry.py:67`、`analysis.py:253` | 這個 node 的 `ShapeRuns`（第 8 章） |
| `time_inputs` | `registry.py:169,684` | （報表 / 除錯） | 帶時間軸的輸入 `[(name, time_dim)]` |
| `k`、`d` | `registry.py:217-218,384-385` | （報表 / 除錯） | 原始 kernel 與 dilation |
| `h0`、`h0_value` | `registry.py:487`、`analysis.py:300` | `analysis.py:275-281` | RNN 常數初始 state（`get_attr` node → 其 tensor） |

`k_fwd` 是唯一的衍生屬性：

```python
# streamization/temporal.py:48-51
@property
def k_fwd(self) -> int:
    """Kernel used for counting emitted frames in forward calls (prevents over-consumption when k < s)."""
    return max(self.k_eff, self.s)
```

原因：當 `k < s`（例如 `MaxPool1d(2, stride=3)`）時，offline 層產生 `(L−2)//3 + 1` 幀。如果串流在湊到 2 幀時就
吐出一個輸出，接下來就得「跳過」一個還沒到的幀——FIFO 需要負的長度。forward 呼叫改用 `k_fwd = 3` 計數，意思是
「整個 stride 格子都到齊才吐」；`flush()` 則用真正的 `k_eff` 計數，讓最後一個不完整的格子仍能產生 offline 的
最後一幀（`builder.py:367`：`k_cnt = spec.k_eff if self.final else spec.k_fwd`）。把這個 pool 丟進 `analyze`
得到 `counts[:8] = [0, 0, 0, 1, 1, 1, 2, 2]`：第一幀在 `T = 3` 出現，而不是 2。

### 2.3 `StateSpec`（`temporal.py:54-104`）

```python
# streamization/temporal.py:58-70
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

| role | 所屬 Kind | 內容 |
|---|---|---|
| `fifo` | `WINDOW` | 過去的輸入幀（初始內容 = left padding，值為 `pad_value`） |
| `sync` | `SYNC` | delay line：某分支「太早到」的幀 |
| `tail` | `CONVT` | overlap-add 的尾巴（`τ = k_eff − s` 個輸出幀） |
| `drop` | `CONVT`、`CROP_HEAD` | 一個 `int8` 假 tensor，其「長度」記錄還要丟掉幾幀 |
| `hold` | `CONVT`、`CROP_TAIL` | 扣住的幀，直到確定它們不是最後 `c` 幀 |
| `h`、`c` | `RNN` | hidden（與 LSTM cell）state；`time_dim=None`，固定 shape |

大小的屬性：

```python
# streamization/temporal.py:76-82
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()
```

帶時間軸的 state：bytes = 幀數 × `frame_numel` × itemsize；RNN state（`time_dim=None`）則由 `_fixed_bytes`
把 `shape` 的具體項相乘，`'B'` 代入 `example_batch`。`concrete_shape(frames, batch_size)`（`:93-104`）同時代入
兩種符號，`init_state()` 就是呼叫它。

### 2.4 `NodeInfo`（`temporal.py:107-149`）

```python
# streamization/temporal.py:111-129
name: str; op: str; target: str
time_dim: Optional[int]; shape: Optional[tuple]; dtype: Optional[torch.dtype]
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

`S, a, b` 是 `Fraction`（第 5 章）；經過 RNN 之後 `a` 是 `-inf`（float）。衍生屬性正好就是報表欄位：
`rate = 1/S`、`rf = b − a + 1`（或 `inf`）、`lookahead = max(b, 0)`（`:135-149`）。
`counts` 是第 6/11 章的 `N(T)` 陣列；`states` 是這個 node 擁有的 `StateSpec` 子清單（`analysis.py:271`）；
`sync_surplus` 把每個輸入分支對應到它的 surplus 陣列（第 11 章）。`live_bytes_here` 是唯一在分析「之後」才寫入的
欄位，由 report 填（`report.py:107`）。

### 2.5 `StreamizeResult`（`temporal.py:152-181`）

```python
# streamization/temporal.py:163-177
def init_state(self, batch_size=None, device=None, dtype=None) -> list:
    bs = batch_size if batch_size is not None else self.example_batch
    out = []
    for spec in self.state_specs:
        if spec.init_tensor is not None:
            t = spec.init_tensor.clone()
        else:
            shape = spec.concrete_shape(spec.init_frames, bs)
            t = torch.full(shape, spec.init_value, dtype=spec.dtype)
        ...
```

每個 state 一開始是 `init_frames` 幀、填滿 `init_value`——conv 的 left zero padding、max-pool 的 `-inf`、空的
delay line——除非它是帶常數 `h0` 的 RNN state，這時直接 clone 儲存的 tensor（batch size 因此固定；README
「Notes / limitations」）。`runner()` 把結果包成 `StreamRunner`（第 14 章）。

### 2.6 `errors.py`

`StreamizationError` 的三個子類別都帶 `(node, reason)`，格式化為 `node 'x': reason`：

| 例外 | 意義 | 丟出處 |
|---|---|---|
| `UnsupportedOpError` | 這個 op 無法沿時間串流 | registry handler（`registry.py`，50 多處）、`axis.py:286,290`（動態長度 / final-state 規則）、`analysis.py:153,270`、`builder.py:279,284`（防禦性） |
| `AxisTrackingError` | 時間軸無法追蹤過某個 node | `axis.py:42`（模型在 2L 或 B+1 跑不動）、`:94,99`（rank 改變 / 多維糾纏）、`:230,237,257`（`_check`）、`registry.py:150,155,179,570,680`（時間軸遺失） |
| `AlignmentError` | 多輸入 node 的輸入 `S` 不同 | 只有 `analysis.py:126` |

## 3. 手算範例：CRNN 的資料結構

```python
import sys, warnings; warnings.simplefilter("ignore")
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import torch
from streamization import streamize
from helpers import classify          # tests/helpers.py: symbolic_trace + classify_graph
from crnn import CRNN
torch.manual_seed(0)
m = CRNN().eval(); x = torch.randn(1, 1, 256)
gm, infos = classify(m, x)            # 只跑階段 1
for n in ("x", "c1", "add", "pool", "gru", "getitem", "fc"):
    i, s = infos[n], infos[n].spec
    print(n, i.op, i.time_dim, i.out_time_dim, i.shape, s.kind.value, s.k_eff, s.s, s.pl, s.pr, s.pad_value, i.S,
          sorted(k for k in s.extra if k != "runs"))
```

階段 1 之後 spec 已填好，但 `S` 仍是 `None`：

```
x        op=placeholder    time_dim=2 out_time_dim=2 shape=(1, 1, 256) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['placeholder']
c1       op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=window    k_eff=5 s=2 pl=2 pr=2 pad_value=0.0 S=None extra_keys=['d', 'k']
add      op=call_function  time_dim=2 out_time_dim=2 shape=(1, 8, 128) kind=sync      k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
pool     op=call_module    time_dim=2 out_time_dim=2 shape=(1, 8, 64) kind=window    k_eff=2 s=2 pl=0 pr=0 pad_value=-inf S=None extra_keys=['d', 'k']
gru      op=call_module    time_dim=1 out_time_dim=1 shape=((1, 64, 16), (1, 1, 16)) kind=rnn       k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['final_state_outputs', 'h0', 'outputs']
getitem  op=call_function  time_dim=1 out_time_dim=1 shape=(1, 64, 16) kind=layout    k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=[]
fc       op=call_module    time_dim=1 out_time_dim=1 shape=(1, 64, 4) kind=pointwise k_eff=1 s=1 pl=0 pr=0 pad_value=0.0 S=None extra_keys=['time_inputs']
```

注意 `gru.shape` 是「shape 的 tuple」（結果是 `(y, h)`）、`gru.spec.extra["outputs"] == [1, None]`，而
`getitem`（`y, _ = self.gru(...)` 裡的 `y`）是時間在第 1 維的 `LAYOUT`。`pool` 的 `pad_value=-inf`。

接著跑完整 pipeline，看同樣的 node 與 state：

```python
r = streamize(gm, x, time_dim=-1)
an = r.analysis.analysis                         # Report -> Analysis
for n in ("x", "c1", "add", "pool", "gru", "fc"):
    i = an.infos[n]
    print(n, i.S, i.a, i.b, i.rate, i.rf, i.lookahead, i.in_frames_per_call, i.out_frames_per_call, i.needs_sync,
          [s.name for s in i.states], i.live_bytes_here)
for s in r.state_specs:
    print(s.name, s.owner, s.role, s.time_dim, s.shape, s.init_frames, s.init_value, s.steady_frames, s.max_frames,
          s.frame_numel, s.bytes_steady, s.bytes_max)
for s, t in zip(r.state_specs, r.init_state(3)):
    print(s.name, tuple(t.shape), t.dtype)
```

```
x      S=1 a=0 b=0 rate=1 rf=1.0 lookahead=0.0 in/call=4 out/call=4 needs_sync=False states=[] live=0
c1     S=2 a=-2 b=2 rate=1/2 rf=5.0 lookahead=2.0 in/call=4 out/call=2 needs_sync=False states=['s0_c1_fifo'] live=416
add    S=2 a=-4 b=4 rate=1/2 rf=9.0 lookahead=4.0 in/call=2 out/call=2 needs_sync=True states=['s2_add_sync_relu'] live=544
pool   S=4 a=-4 b=6 rate=1/4 rf=11.0 lookahead=6.0 in/call=2 out/call=1 needs_sync=False states=['s3_pool_fifo'] live=480
gru    S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=['s4_gru_h'] live=512
fc     S=4 a=-inf b=6 rate=1/4 rf=inf lookahead=6.0 in/call=1 out/call=1 needs_sync=False states=[] live=400

s0_c1_fifo           owner=c1    role=fifo time_dim=2 shape=('B', 1, 'T') init=2 init_value=0.0 steady=4 max=4 frame_numel=1 bytes_steady=16 bytes_max=16
s1_c2_fifo           owner=c2    role=fifo time_dim=2 shape=('B', 8, 'T') init=1 init_value=0.0 steady=2 max=2 frame_numel=8 bytes_steady=64 bytes_max=64
s2_add_sync_relu     owner=add   role=sync time_dim=2 shape=('B', 8, 'T') init=0 init_value=0.0 steady=1 max=1 frame_numel=8 bytes_steady=32 bytes_max=32
s3_pool_fifo         owner=pool  role=fifo time_dim=2 shape=('B', 8, 'T') init=0 init_value=-inf steady=0 max=1 frame_numel=8 bytes_steady=0 bytes_max=32
s4_gru_h             owner=gru   role=h    time_dim=None shape=(1, 'B', 16) init=0 init_value=0.0 steady=0 max=0 frame_numel=0 bytes_steady=64 bytes_max=64

s0_c1_fifo           (3, 1, 2) torch.float32
s1_c2_fifo           (3, 8, 1) torch.float32
s2_add_sync_relu     (3, 8, 0) torch.float32
s3_pool_fifo         (3, 8, 0) torch.float32
s4_gru_h             (1, 3, 16) torch.float32
```

第 1 章報表的每個數字都是這裡的某個欄位：`state_frames` 欄是該 node 帶時間軸 state 的 `steady_frames` 總和
（RNN state 則顯示 `fixed`），`keeping_bytes` 是 `bytes_steady` 的總和（`report.py:164-165`）；
`keeping buffer = 176 bytes (steady), 208 (max)` 就是 `16+64+32+0+64` 與 `16+64+32+32+64`。`init_state(3)`
把每個 `'B'`換成 3、每個 `'T'` 換成 `init_frames`：`c1` 的 FIFO 以它的 2 個 left-padding 零開始，`c2` 的是 1 個，
delay line 與 pool 的 FIFO 從空的開始，GRU state 是 `(num_layers=1, B, 16)` 的零。

最後是結果的額外屬性與例外：

```
hop 4 min_hop 4 example_batch 1 time_dim 2
input_shape (1, 1, 256) input_dtype torch.float32 batch_dim 0 output_time_dims 1
```

```python
class Soft(nn.Module):
    def forward(self, x): return F.softmax(x, dim=-1)
class Flat(nn.Module):
    def forward(self, x): return x.flatten(1)
for M in (Soft, Flat):
    try: streamize(M(), torch.randn(1, 2, 20))
    except StreamizationError as e: print(type(e).__name__, "| node =", e.node, "| reason =", e.reason)
# AlignmentError 正常情況下碰不到（S 不同必然長度不同，會先在階段 1 被擋）——強迫它發生：
gm, infos = classify(Res(), torch.randn(1, 2, 20))      # Res: self.c(x) + x，c 是 Conv1d(2, 2, 3, padding=1)
infos["c"].spec.s = 2                                    # 階段 1 之後竄改 conv 的 stride
analyze(gm, infos)
```

```
UnsupportedOpError | node = softmax | reason = operates along the time axis (not streamable)
AxisTrackingError | node = flatten | reason = time length 20 -> 40 does not match the layout rule (expected 20)
AlignmentError | node = add | reason = inputs have different frame rates (c: S=2, x: S=1)
```

## 4. 練習

**E1.** `s3_pool_fifo` 是 `init=0, steady=0, max=1` 且 `init_value=-inf`。請由 `pool` 的 `TemporalSpec`
（`k_eff=2, s=2, pl=0, pad_value=-inf`）解釋這四個數字。

<details><summary>參考解答</summary>

`init_frames = pl = 0`（`analysis.py:221-222` 把 `spec.pl` 當 `init_frames` 傳入），其值是該層的 `pad_value`，
max-pooling 是 `-inf`。Steady state 時 pool 每次收到 `in/call = 2` 幀，`k = s = 2` 兩幀全部消耗，FIFO 剩 0。
Warm-up 期間到達 pool 的幀數可能是奇數（前面的 conv 鏈有 lookahead），所以會有一幀在 FIFO 等待：`max = 1`，
這也是 `keeping bytes (max)` 比 steady 值多 32 bytes 的原因。
</details>

**E2.** 某模型回傳 `y, h = self.gru(x)`（兩者都回傳）。`result.output_time_dims` 是什麼？`concat_outputs` 對第二項
做什麼？用 `streamize(M(), torch.randn(2, 20, 3), time_dim=1)` 驗證。

<details><summary>參考解答</summary>

`(1, None)`：`__init__.py:34` 的 `tree_map` 把 `y` 的 `getitem` node 映成其 `out_time_dim` 1，把 `h` 的
`getitem_1` node（帶 `extra["final_state"]` 的 `CONST`）映成 `None`。`concat_outputs`（`runner.py:70-75`）
沿第 1 維串接 `y` 的 chunk，而 `h` 只保留「最後一個」chunk 的值（`items[-1]`），這正好就是 offline 的 final state。
</details>

**E3.** 給一個帶常數初始 state 的模型：`self.g(x, self.h0)`，`h0 = nn.Parameter(torch.randn(1, 2, 4))`，然後呼叫
`result.init_state(5)`。state 的 shape 是什麼？哪個 `StateSpec` 欄位解釋了它？

<details><summary>參考解答</summary>

`(1, 2, 4)`——batch size 5 被忽略。`init_state`（`temporal.py:167-168`）在 `spec.init_tensor` 有值時直接 clone，
而 `analysis.py:262,267` 從 `extra["h0_value"]`（在 `analysis.py:300` 解析出的 `get_attr` tensor）設定它。
這就是 README roadmap 記載的限制「`init_state` with a different batch size when the model carries a constant `h0`」。
</details>

**E4.** 對 `(B, C, T)` 輸入做 `x.flatten(1)`，是哪個階段、哪個函式、哪一行拒絕它？為什麼訊息是
「time length 20 -> 40 does not match the layout rule」而不是「time axis entangled」？

<details><summary>參考解答</summary>

階段 1，`axis.py:_check` 第 257 行。`x.flatten(1)` 把 `(1, 2, 20) → (1, 40)`、`(1, 2, 40) → (1, 80)`：只有一維
隨 `L` 變，所以 `_varying_dim` 開心地把第 1 維當成「時間」，沒有多維糾纏的錯誤。registry 把 `flatten` 分類為
`LAYOUT`，其長度規則（`_expected_out_len`，`axis.py:214-215`）是 `L_out == L_in`；`20 → 40` 違反它，所以一致性
檢查抓到了被合併的軸。第 8 章會詳細講這個檢查。
</details>

## 下一章

[第 8 章 — 時間軸追蹤](ch08_axis_tracking_zh.md)：`classify_graph` 如何靠跑三次 `ShapeProp` 找出每個 node 的
時間維，以及在接受 handler 的 `TemporalSpec` 之前套用的每一條一致性規則。
