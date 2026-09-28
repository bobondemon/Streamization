# 第 11 章 — 分析 pass 2：幀數模擬與 state 大小

[← 回大綱](table_of_content_zh.md) · English: [ch11_analysis_counts_and_states.md](ch11_analysis_counts_and_states.md) · 下一章：[第 12 章 — Builder I：基礎機制、window 與 sync](ch12_builder_window_and_sync_zh.md)

## 目標

* 逐段讀懂 `_pass_counts`（`analysis.py:189-271`）：它對 `T = 0 … T_max` 的整個向量，逐 node 算出 `N(T)`，並為每個需要記憶的 node 建立 `StateSpec`。
* 知道 `StateSpec` 每個欄位的來源：名稱、角色、shape 符號、`init / steady / max` 幀數、`frame_numel`、bytes。
* 看懂 transposed conv 的 `tail / drop / hold` 與 RNN 的 `h / c` 如何從幀數向量或 shape run 導出。

先備知識：[第 5 章](ch05_fractional_rates_and_min_hop_zh.md)（transposed conv 的 `tau, D, h`、crop）、[第 6 章](ch06_exact_fifo_semantics_zh.md)（FIFO 語意、各 Kind 的 `N(T)` 規則、steady-state 定理）、[第 7 章](ch07_pipeline_and_data_structures_zh.md)（`StateSpec`、`'B'` / `'T'` 符號）、[第 10 章](ch10_analysis_rf_pass_zh.md)（`analyze`、`_time_inputs`、`T_max`）。

## 1. 觀念

### 1.1 Pass 2 產生什麼

第 6 章 §1.2 已經列出每種 `Kind` 的 `N(T)` 規則與它要保存的 state：`N(T)` 是網路看過 `T` 個輸入幀之後，某個 node 已經吐出的幀數；state 的大小是幾個 `N` 的差（例如 window 的 FIFO 是 `pl + N_in − s·N`）。Pass 2 就是把這些規則寫成程式：`analyze` 依拓撲順序對每個 node 呼叫一次 `_pass_counts`（`analysis.py:379-381`），每次產生

* `info.counts`：這個 node 的 `N(T)`，一個長度 `T_max + 1` 的 NumPy 陣列；
* 零到三個 `StateSpec`，加進全域的 `states` 清單，也記在 `info.states`；
* 對 `SYNC` node，另外記下每個分支的多餘幀數 `info.sync_surplus` 與旗標 `info.needs_sync`。

`N(T)` 只對單純的 window 鏈有閉式解（第 6 章 §1.2）；合流取 `min`、transposed conv 與 crop 有 `max(0, …)`，一般 graph 沒有簡單的公式，所以 library 一律用模擬。

### 1.2 模擬向量

`T = arange(T_max + 1)`，`T_steady = T_max`（`analysis.py:383-384`；`T_max` 怎麼選在第 10 章 §1.3）。每個 node 的規則都是對整個陣列做 NumPy 運算，一次算完所有 `T`。兩個細節：

* `T` 含 **每一個整數**，不只是 hop 的倍數。第 6 章 §1.5 說過，一個 node 吐了幾幀只取決於總共看過幾幀，所以不論怎麼切塊，每次呼叫結束時的狀態都是這個陣列裡的某一個 `T`。對所有 `T` 取 `max()`，得到的就是任何切塊方式下 state 可能達到的最大幀數。
* `T_max` 是 hop 的倍數，所以 `frames[T_steady]` 是某次呼叫結束時的大小，也就是 warm-up 之後呼叫之間保存的 steady 大小（第 10 章 §1.3、練習 E3）。

### 1.3 各 Kind 的規則

`N_in` 是參考輸入（第 10 章 §2.1）的幀數陣列。每個 state 由三樣東西決定：幀數陣列 `frames`（每個 `T` 時存了幾幀）、初始內容（`init_frames` 幀、值 `init_value`），以及一幀的 shape 從哪個 tensor 取：

| Kind | `N(T)` | state | `frames` | 初始內容 | shape 取自 |
|---|---|---|---|---|---|
| placeholder | `T` | — | | | |
| `POINTWISE`、`LAYOUT` | `N_in` | — | | | |
| `SYNC` | `min_i N_i` | `sync_<分支>`（只在該分支 `surplus.max() > 0` 時） | `N_i − N` | 0 幀 | 該分支 |
| `WINDOW` | `max(0, (pl + N_in − k_fwd) // s + 1)` | `fifo` | `pl + N_in − s·N` | `pl` 幀的 `pad_value` | 輸入 |
| `CONVT` | `N1 = s·N_in`、`N2 = max(0, N1 − p)`、`N = max(0, N2 − h)` | `tail` | 固定 `tau` | `tau` 幀的 0 | 輸出 |
| | | `drop`（`p > 0` 時） | `max(0, p − N1)` | `p` | `('T',)`、`int8` |
| | | `hold`（`h > 0` 時） | `min(N2, h)` | 0 幀 | 輸出 |
| `UPSAMPLE` | `f·N_in` | — | | | |
| `CROP_HEAD` | `max(0, N_in − c)` | `drop` | `max(0, c − N_in)` | `c` | `('T',)`、`int8` |
| `CROP_TAIL` | `max(0, N_in − c)` | `hold` | `min(N_in, c)` | 0 幀 | 輸入 |
| `RNN` | `N_in` | `h`（LSTM 再加 `c`） | 不隨 `T` 改變 | 全零，或常數 `h0` | shape run 的第二個輸出 |

三點說明：

* **shape 取自輸入或輸出。** `fifo`、`sync` 與 crop 的 `hold` 存的是「還沒處理的輸入幀」，所以一幀的 shape 取自輸入；transposed conv 的 `tail` 與 `hold` 存的是 overlap-add 之後的輸出位置（§1.4），所以取自輸出。
* **`drop` 只記一個數字。** 開頭還要丟幾幀只是一個整數，但串流 graph 的 state 必須是 tensor，所以用一個 shape `('T',)`、dtype `int8` 的 tensor 的 **長度** 來記（第 13 章）。每幀的元素數是 1，所以每幀佔 1 byte。
* **為什麼只在 `surplus` 為正時建 `sync`。** 分支的 `surplus = N_i − N` 恆為 0 表示它從不超前，不需要 delay line（練習 E2）；但所有分支的 surplus 都會存進 `sync_surplus`，給第 4 章的 `sync_details` 回報每個分支的 delay。

window 用 `k_fwd = max(k_eff, s)` 而不是 `k_eff` 計數，理由在第 6 章練習 E3。

### 1.4 Transposed conv 的幀數與三個 state

第 5 章 §1.2 說明了 transposed conv 為什麼需要 `tail`、`drop`、`hold`，以及三個常數

```
tau = max(k_eff − s, 0)              # 相鄰兩個輸入幀的貢獻重疊幾個位置
D   = p + max(0, s − k_eff)          # offline 在結尾丟掉幾個位置
h   = max(0, D − tau − op)           # forward 必須先扣住幾個位置
```

這裡看 pass 2 怎麼用它們算幀數。以 `k_eff = 4`、`s = 2` 為例，輸入幀 `i` 的貢獻加到累加器的位置 `i·s … i·s + k_eff − 1`：

```
input frame 0 :  [c c c c]
input frame 1 :      [c c c c]
input frame 2 :          [c c c c]
accumulator   :  ─────────────── n 個輸入後有 (n−1)·s + k_eff = n·s + tau 個位置
                                  ^^ 最後 tau 個位置還在等第 n 個輸入幀
```

看過 `N_in` 個輸入幀之後，累加器有 `s·N_in + tau` 個位置，前 `N1 = s·N_in` 個已經加完所有貢獻，最後 `tau` 個還在等下一個輸入幀，存在 `tail` state（大小固定是 `tau`；一開始是 `tau` 個 0，第一個輸入幀的貢獻直接加上去）。完成的 `N1` 個位置裡，offline 輸出不要最前面的 `p` 個，所以串流版先丟掉它們，剩 `N2 = max(0, N1 − p)` 個；`drop` state 記「還要丟幾個」，也就是 `max(0, p − N1)`。最後，這 `N2` 個位置中最新的 `h` 個可能屬於 offline 在結尾丟掉的那 `D` 個，要等 `flush` 才知道，所以先扣在 `hold` state 裡（`min(N2, h)` 個），吐出的是 `N = max(0, N2 − h)` 個。§3.2 用 `convt_big_padding` 逐幀驗證。

### 1.5 名稱、shape 與 bytes

* **名稱**是 `s{i}_{node}_{role}`，`i` 是這個 state 在全域 `states` 清單中的位置；`sync` state 再加上分支名稱，例如 `s2_add_sync_relu`（`analysis.py:206-207`）。
* **shape**：`_state_shape` 把範例 shape 的時間維換成 `'T'`、batch 維換成 `'B'`，例如 `('B', 8, 'T')`（第 7 章 §1.3）。
* **`frame_numel`**：一幀的元素個數，也就是範例 shape 裡時間維以外所有維的乘積 — **包含範例的 batch 大小**（練習 E3）。RNN 的 state 沒有時間維，`frame_numel = 0`。
* **bytes**（`temporal.py:76-91`）：有時間維的 state 是 `幀數 × frame_numel × itemsize`；RNN 的 state 是 shape 裡整數維的乘積，`'B'` 以 `example_batch`（第 10 章 §2.3）代入，再乘 `itemsize`。所有 state 加總就是 keeping buffer（`analysis.py:73-79`，第 6 章 §1.7）。
* **整數幀**（`analysis.py:302-338` `_assign_int_states`，在主迴圈之後的 `analysis.py:393` 執行）：量化 graph 裡，輸入是 `dequantize` 的 FIFO、delay line 或 crop hold，會改用該 dequantize 的整數 dtype，`init_value` 變成整數域裡的 padding 值 — 0 對應 zero point，max-pool 的 `-inf` 對應 `quant_min`（`Decoder.encode`，`registry/handlers/quant.py`；對照表見 `docs/pt2e.md`）。幀數不變 — dequantize 不增減任何幀 — 所以只有 `dtype`、`init_value` 以及因此而來的 bytes 改變：int8 時是四分之一。spec 把 decoder 記在 `extra["int_state"]` 給 builder 用（第 12 章 §1.6）。padding 值沒有精確的整數表示時，state 維持 float。

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| 模擬向量 | `analysis.py:383-384` | `T_steady = T_max`、`T = arange(T_max + 1)` |
| pass 2 主迴圈 | `analysis.py:379-381` | 拓撲順序，共用一個 `states` 清單 |
| state 的 shape 符號 | `analysis.py:161-170` `_state_shape` | `'T'` / `'B'` |
| 一幀的元素數 | `analysis.py:176-181` `_frame_numel` | 含範例 batch |
| 幀數陣列 → `StateSpec` | `analysis.py:181-186` `_mk_state` | `steady = frames[T_steady]`、`max = frames.max()` |
| 各 Kind 規則 | `analysis.py:189-271` `_pass_counts` | POINTWISE `:205`、SYNC `:207`、WINDOW `:217`、CONVT `:223`、UPSAMPLE `:240`、CROP `:242`、`:246`、RNN `:250` |
| transposed-conv 常數 | `analysis.py:101-105` `_convt_consts` | 第 5 章 §2 |
| 常數 `h0` | `analysis.py:287-294` `_rnn_h0` | `h0_value` 在第 10 章 §2.3 取出 |
| state 的 bytes | `temporal.py:76-91` | `bytes_steady`、`bytes_max`、`_fixed_bytes` |
| keeping buffer 總和 | `analysis.py:73-79` | 對 `state_specs` 加總 |

### 2.1 三個小工具

```python
# streamization/analysis.py:161-186
def _state_shape(shape: tuple, time_dim: Optional[int], batch_dim: Optional[int]) -> tuple:
    out = []
    for i, d in enumerate(shape):
        if i == time_dim:
            out.append("T")
        elif batch_dim is not None and i == batch_dim:
            out.append("B")
        else:
            out.append(int(d))
    return tuple(out)


def _frame_numel(shape: tuple, time_dim: int) -> int:
    n = 1
    for i, d in enumerate(shape):
        if i != time_dim:
            n *= int(d)
    return n


def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)
```

* `_state_shape` 的 `shape` 是某個 node 在第 8 章 base run 的 shape（`NodeInfo.shape`），`time_dim`、`batch_dim` 是那個 node 的時間維與 batch 維。
* `_frame_numel` 把時間維以外的維都乘起來；batch 維沒有被跳過，所以用的是範例輸入的 batch 大小。
* `_mk_state` 把 §1.3 的三樣東西包成 `StateSpec`：`frames` 陣列只留下兩個數，`steady_frames = frames[T_steady]` 與 `max_frames = frames.max()`；`init_frames` 與 `init_value` 由規則直接給。

### 2.2 `_pass_counts` 的開頭

```python
# streamization/analysis.py:189-203
def _pass_counts(node: Node, info: NodeInfo, infos: dict, T: np.ndarray, T_steady: int, states: list) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.counts = T.copy()
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    src, src_t = ins[0]
    N_in = src.counts
    idx = len(states)
    sname = lambda role, extra="": f"s{idx + len([s for s in states if s.owner == node.name])}_{node.name}_{role}{extra}"
```

* 前幾行和 pass 1 一樣（第 10 章 §2.2）：跳過 `CONST` 與 `output`；placeholder 看過 `T` 幀就吐出 `T` 幀；沒有帶時間軸輸入的 node 也跳過，它們的 `counts` 留在 `None`。
* `src` 是參考輸入的 `NodeInfo`，`src_t` 是它的時間維，`N_in` 是它的幀數陣列。
* `sname` 產生 state 名稱：`idx` 是處理這個 node 之前清單的長度，再加上這個 node 已經建立的 state 數，所以數字就是新 state 在清單中的位置。

### 2.3 Pointwise、sync、window

```python
# streamization/analysis.py:205-222
if k in (Kind.POINTWISE, Kind.LAYOUT):
    info.counts = N_in.copy()
elif k is Kind.SYNC:
    N = np.minimum.reduce([i.counts for i, _ in ins])
    info.counts = N
    for i, t in ins:
        surplus = i.counts - N
        info.sync_surplus[i.name] = surplus
        if surplus.max() > 0:
            info.needs_sync = True
            states.append(_mk_state(sname("sync", f"_{i.name}"), node.name, "sync", i.shape, t, i.batch_dim, i.dtype,
                                    surplus, 0, 0.0, T_steady, _frame_numel(i.shape, t)))
elif k is Kind.WINDOW:
    N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
    info.counts = N
    frames = spec.pl + N_in - spec.s * N
    states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                            frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t)))
```

* `SYNC`：`np.minimum.reduce` 對所有分支逐元素取最小值 — 合流點只能吐出每個分支都已經到的幀（第 4 章 §1.4）。每個分支的 surplus 都存下來，只有真的會超前的分支才建 `sync` state；它的 shape、dtype 取自那個分支（`i`），初始是 0 幀。
* `WINDOW`：就是 §1.3 表格那一列。FIFO 的 shape、dtype 取自輸入 `src`，初始是 `pl` 幀的 `pad_value`（max pool 是 `−inf`）。

### 2.4 Transposed conv、upsample、crop

```python
# streamization/analysis.py:223-249
elif k is Kind.CONVT:
    tau, D, h = _convt_consts(spec)
    N1 = spec.s * N_in
    N2 = np.maximum(0, N1 - spec.p)
    N = np.maximum(0, N2 - h)
    info.counts = N
    out_t = spec.out_time_dim
    out_shape = info.shape
    # tail: fixed tau frames of the (bias-free) output
    states.append(_mk_state(sname("tail"), node.name, "tail", out_shape, out_t, info.batch_dim, info.dtype,
                            np.full_like(T, tau), tau, 0.0, T_steady, _frame_numel(out_shape, out_t)))
    if spec.p > 0:
        states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                np.maximum(0, spec.p - N1), spec.p, 0.0, T_steady, 1))
    if h > 0:
        states.append(_mk_state(sname("hold"), node.name, "hold", out_shape, out_t, info.batch_dim, info.dtype,
                                np.minimum(N2, h), 0, 0.0, T_steady, _frame_numel(out_shape, out_t)))
elif k is Kind.UPSAMPLE:
    info.counts = spec.f * N_in
elif k is Kind.CROP_HEAD:
    info.counts = np.maximum(0, N_in - spec.crop)
    states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                            np.maximum(0, spec.crop - N_in), spec.crop, 0.0, T_steady, 1))
elif k is Kind.CROP_TAIL:
    info.counts = np.maximum(0, N_in - spec.crop)
    states.append(_mk_state(sname("hold"), node.name, "hold", src.shape, src_t, src.batch_dim, src.dtype,
                            np.minimum(N_in, spec.crop), 0, 0.0, T_steady, _frame_numel(src.shape, src_t)))
```

* `CONVT`：第 232-234 行是 §1.4 的 `N1, N2, N`。`tail` 一定建立，即使 `tau = 0`（那時是一個 0 幀的 state）；它的 shape 取自本 node 的輸出（`info.shape`、`out_t`）。註解說 tail 存的是 **不含 bias** 的部分和，原因在第 13 章。`drop` 只在 `p > 0` 時、`hold` 只在 `h > 0` 時建立。
* `drop` 的 shape 直接寫成 `("T",)`、時間維 0、沒有 batch 維、dtype `int8`、`frame_numel = 1`：它只是一個長度計數器（§1.3）。
* `UPSAMPLE`：每個輸入幀變成 `f` 個輸出幀，沒有 state。
* `CROP_HEAD` 用 `drop` 丟掉開頭 `c` 幀；`CROP_TAIL` 用 `hold` 扣住最新的 `c` 幀，直到 `flush` 才丟掉（第 5 章 §1.4）。

### 2.5 RNN

```python
# streamization/analysis.py:250-277
elif k is Kind.RNN:
    info.counts = N_in.copy()
    # hidden state(s): shape from the module's second output
    runs = spec.extra["runs"]
    if spec.extra.get("flat_outputs"):       # ATen: (out, h[, c]) instead of (out, h | (h, c))
        h_shape, h_dtype = runs.base[1:], runs.dtype[1:]
        h_bdim = runs.batch_dim[1:] if isinstance(runs.batch_dim, tuple) else None
        if len(h_shape) == 1:
            h_shape, h_dtype, h_bdim = h_shape[0], h_dtype[0], (h_bdim[0] if h_bdim else None)
    else:
        h_shape = runs.base[1]
        h_dtype = runs.dtype[1]
        h_bdim = runs.batch_dim[1] if isinstance(runs.batch_dim, tuple) else None
    if spec.recipe_args.get("lstm"):
        for i, role in enumerate(("h", "c")):
            st = StateSpec(name=sname(role), owner=node.name, role=role, time_dim=None,
                           shape=_state_shape(h_shape[i], None, h_bdim[i] if isinstance(h_bdim, tuple) else None),
                           dtype=h_dtype[i], frame_numel=0)
            st.init_tensor = _rnn_h0(spec, i)
            states.append(st)
    else:
        st = StateSpec(name=sname("h"), owner=node.name, role="h", time_dim=None,
                       shape=_state_shape(h_shape, None, h_bdim), dtype=h_dtype, frame_numel=0)
        st.init_tensor = _rnn_h0(spec, None)
        states.append(st)
else:
    raise UnsupportedOpError(node.name, f"no count rule for kind {k}")
info.states = [s for s in states if s.owner == node.name]
```

* RNN 每個輸入幀吐一個輸出幀，所以 `counts` 就是 `N_in`。
* hidden state 的大小不隨 `T` 改變，所以不用 `_mk_state`，直接建 `StateSpec`：`time_dim=None`、`frame_numel=0`，幀數欄位都留在預設的 0。
* shape 從哪來？RNN node 的值是 tuple `(y, h)`（LSTM 是 `(y, (h, c))`），第 8 章的 shape run 對 tuple 的每個元素分別記錄了 shape、dtype 與 batch 維（`ShapeRuns` 的 `base`、`dtype`、`batch_dim` 也是 tuple）。第 260-262 行取出第二個元素，也就是 `h` 或 `(h, c)` 的那一份。RNN 的 ATen 形式（來自 `torch.export` 的 `aten.lstm.input`，或 `export_for_streaming` 寫出的同 schema `streamization::lstm` op；見 `docs/pt2e.md`）改回傳扁平的 `(y, h, c)`，並以 `extra["flat_outputs"]` 標明；這時第 254-258 行取 `y` 之後的全部元素，得到同樣的 `h` 或 `(h, c)`。LSTM 分支對 `h`、`c` 各建一個 state。
* `init_tensor`：若模型給了常數初始 state，`_rnn_h0`（`:280-287`）從第 10 章 §2.3 存的 `extra["h0_value"]` 取出對應的 tensor（LSTM 用索引 0、1 分別取 `h0`、`c0`）；否則是 `None`，表示從全零開始。
* 最後一行把這個 node 擁有的 state 記進 `info.states`，給 builder 與報表使用。

### 2.6 Bytes

```python
# streamization/temporal.py:76-91
@property
def bytes_steady(self) -> int:
    return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

@property
def bytes_max(self) -> int:
    return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

def _fixed_bytes(self) -> int:
    n = 1
    for d in self.shape:
        if isinstance(d, int):
            n *= d
        elif d == "B" and self.example_batch is not None:
            n *= self.example_batch
    return n * self.itemsize
```

`itemsize` 是 dtype 一個元素的 bytes（`float32` 是 4、`int8` 是 1）。有時間維的 state 用幀數乘 `frame_numel`；RNN 的 state（`time_dim is None`）用 `_fixed_bytes`，steady 與 max 相同。

## 3. 手算範例

以下程式碼依序在同一個 Python session 裡執行（從 repo 根目錄）。

### 3.1 CRNN 的 `StateSpec`

```python
import sys, warnings
sys.path.insert(0, "tests"); sys.path.insert(0, "examples")
import numpy as np
import torch, torch.nn as nn
from streamization.analysis import analyze, _convt_consts
from helpers import classify
from crnn import CRNN
from model_zoo import by_name

torch.manual_seed(0)
gm, infos = classify(CRNN().eval(), torch.randn(1, 1, 256))
an = analyze(gm, infos)
for s in an.state_specs:
    print(f"{s.name:17s} {s.role:4s} owner={s.owner:4s} time_dim={s.time_dim} shape={s.shape} init={s.init_frames}({s.init_value}) "
          f"steady={s.steady_frames} max={s.max_frames} numel={s.frame_numel} bytes={s.bytes_steady}/{s.bytes_max}")
print(an.keeping_bytes_steady, an.keeping_bytes_max)
print(an.infos["add"].needs_sync, {k: v[:8].tolist() for k, v in an.infos["add"].sync_surplus.items()})
```

```
s0_c1_fifo        fifo owner=c1   time_dim=2 shape=('B', 1, 'T') init=2(0.0) steady=4 max=4 numel=1 bytes=16/16
s1_c2_fifo        fifo owner=c2   time_dim=2 shape=('B', 8, 'T') init=1(0.0) steady=2 max=2 numel=8 bytes=64/64
s2_add_sync_relu  sync owner=add  time_dim=2 shape=('B', 8, 'T') init=0(0.0) steady=1 max=1 numel=8 bytes=32/32
s3_pool_fifo      fifo owner=pool time_dim=2 shape=('B', 8, 'T') init=0(-inf) steady=0 max=1 numel=8 bytes=0/32
s4_gru_h          h    owner=gru  time_dim=None shape=(1, 'B', 16) init=0(0.0) steady=0 max=0 numel=0 bytes=64/64
176 208
True {'relu_1': [0, 0, 0, 0, 0, 0, 0, 0], 'relu': [0, 0, 0, 1, 1, 1, 1, 1]}
```

幀數（`init / steady / max`）在第 6 章 §3.3 逐層手算過；這裡看其他欄位怎麼來：

* **名稱**：`c1`、`c2` 各有一個 FIFO（`s0`、`s1`）；處理 `add` 時清單長度是 2，所以它的 sync state 是 `s2_add_sync_relu`。
* **shape 與 `frame_numel`**：`c1` 的 FIFO 存的是輸入 `x` 的幀，`x` 是 `(1, 1, 256)`，所以 shape 是 `('B', 1, 'T')`，一幀 `1 × 1 = 1` 個元素。`c2`、`pool` 的 FIFO 與 sync state 存的是 8 個 channel 的幀，一幀 8 個元素。
* **sync**：`relu_1` 的 surplus 恆為 0，`relu` 從 `T = 3` 起超前 1 幀，所以只有 `relu` 分支有 state，`needs_sync` 是 `True`。
* **GRU**：`h` 的 shape 是 GRU 第二個輸出 `(num_layers, B, hidden) = (1, 1, 16)`，batch 維換成 `'B'`；bytes 是 `1 × 1 × 16 × 4 = 64`，steady 與 max 相同。
* **bytes**：`4·1·4 = 16`、`2·8·4 = 64`、`1·8·4 = 32`、pool 的 steady `0`、max `1·8·4 = 32`、GRU `64`。steady 總和 `176`、max 總和 `208`，就是 `examples/output/crnn/report.txt:16` 的 keeping buffer。

### 3.2 Transposed conv：`convt_big_padding`

`model_zoo/upsample.py:19-22`：`ConvTranspose1d(k=4, s=2, p=3) → ReLU → ConvTranspose1d(k=3, s=2, p=4, op=1)`。第一層 `tau = 4 − 2 = 2`、`D = 3`、`h = 3 − 2 − 0 = 1`；第二層 `tau = 1`、`D = 4`、`h = 4 − 1 − 1 = 2`。先用 §1.4 的公式手算第一層在 `T = 0 … 5` 的幀數：

| `T` | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `N1 = 2T` | 0 | 2 | 4 | 6 | 8 | 10 |
| `N2 = max(0, N1 − 3)` | 0 | 0 | 1 | 3 | 5 | 7 |
| `N = max(0, N2 − 1)` | 0 | 0 | 0 | 2 | 4 | 6 |
| `drop = max(0, 3 − N1)` | 3 | 1 | 0 | 0 | 0 | 0 |
| `hold = min(N2, 1)` | 0 | 0 | 1 | 1 | 1 | 1 |

```python
e = by_name("convt_big_padding")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
for n in ("body_0", "body_2"):
    print(n, "tau,D,h =", _convt_consts(an.infos[n].spec))
print("body_0 counts[:6] =", an.infos["body_0"].counts[:6].tolist())
for s in an.state_specs:
    print(f"{s.name:16s} {s.role:5s} shape={s.shape} dtype={s.dtype} init={s.init_frames} steady={s.steady_frames} max={s.max_frames} numel={s.frame_numel}")
```

```
body_0 tau,D,h = (2, 3, 1)
body_2 tau,D,h = (1, 4, 2)
body_0 counts[:6] = [0, 0, 0, 2, 4, 6]
s0_body_0_tail   tail  shape=('B', 2, 'T') dtype=torch.float32 init=2 steady=2 max=2 numel=2
s1_body_0_drop   drop  shape=('T',) dtype=torch.int8 init=3 steady=0 max=3 numel=1
s2_body_0_hold   hold  shape=('B', 2, 'T') dtype=torch.float32 init=0 steady=1 max=1 numel=2
s3_body_2_tail   tail  shape=('B', 1, 'T') dtype=torch.float32 init=1 steady=1 max=1 numel=1
s4_body_2_drop   drop  shape=('T',) dtype=torch.int8 init=4 steady=0 max=4 numel=1
s5_body_2_hold   hold  shape=('B', 1, 'T') dtype=torch.float32 init=0 steady=2 max=2 numel=1
```

`counts` 和表格的 `N` 一致；`drop` 從 3 降到 0（`init 3、steady 0、max 3`），`hold` 在 `T = 2` 起固定 1 幀。第一層的三個數字正是 `tests/test_convtranspose.py:36-41` 斷言的 `tail 2、drop 3、hold 1`。`tail` 與 `hold` 的 shape 取自 conv 的 **輸出**：第一層輸出 2 個 channel、第二層輸出 1 個，所以 `numel` 分別是 2 與 1。

### 3.3 LSTM 的常數初始 state

`model_zoo/rnn.py:60-72` 的 `lstm_constant_h0`：一個 LSTM，初始 state `(self.h0, self.c0)` 是模型的 buffer。

```python
e = by_name("lstm_constant_h0")
m = e.build().eval()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    gm, infos = classify(m, e.example_input(), e.time_dim)
an = analyze(gm, infos)
print(str(caught[0].message)[:51])
for s in an.state_specs:
    print(s.name, s.role, s.shape, s.time_dim, s.frame_numel, tuple(s.init_tensor.shape), s.bytes_steady)
print(torch.equal(an.state_specs[0].init_tensor, m.h0), torch.equal(an.state_specs[1].init_tensor, m.c0))
```

```
batch axis tracking disabled: node 'rnn' fails when
s0_rnn_h h (1, 2, 4) None 0 (1, 2, 4) 32
s1_rnn_c c (1, 2, 4) None 0 (1, 2, 4) 32
True True
```

* LSTM 建立 `h`、`c` 兩個 state，`init_tensor` 就是模型的 `h0`、`c0`。
* `h0` 的 batch 大小固定是 2，第 8 章的 `B + 1` run 會失敗，所以 batch 軸追蹤被關掉（第 8 章 §3.5 的警告），shape 裡沒有 `'B'`，是具體的 `(1, 2, 4)`。bytes 是 `1 × 2 × 4 × 4 = 32`。

## 4. 練習

**E1.** `convt_output_padding`（`model_zoo/upsample.py:14-16`）是 `ConvTranspose1d(k=5, s=3, p=2, op=2) → Tanh → ConvTranspose1d(k=4, s=2, p=1, op=1)`。算出兩層的 `tau, D, h`，預測每層有哪些 state 與它們的 `init / steady / max`。

<details><summary>參考解答</summary>

第一層：`tau = 5 − 3 = 2`、`D = 2 + 0 = 2`、`h = max(0, 2 − 2 − 2) = 0`。第二層：`tau = 4 − 2 = 2`、`D = 1`、`h = max(0, 1 − 2 − 1) = 0`。兩層都有 `tail`（固定 2 幀）與 `drop`（`init` 分別是 `p = 2`、`1`，丟完後是 0），`h = 0` 所以沒有 `hold`（`analysis.py:244` 的 `if h > 0` 被跳過）。

```python
e = by_name("convt_output_padding")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in an.state_specs])
```

```
[('s0_body_0_tail', 'tail', 2, 2, 2), ('s1_body_0_drop', 'drop', 2, 0, 2), ('s2_body_2_tail', 'tail', 2, 2, 2), ('s3_body_2_drop', 'drop', 1, 0, 1)]
```
</details>

**E2.** 兩條相同的 `Conv1d(2, 2, 3, padding=1)` 分支相加（`tests/test_sync.py:22-32`）。`add` 會有 `sync` state 嗎？`needs_sync` 與 `sync_surplus` 是什麼？

<details><summary>參考解答</summary>

兩條分支的 `b` 都是 1，每個 `T` 吐出的幀數相同，所以 `N_a = N_b = N`，兩個 surplus 都恆為 0：沒有 `sync` state，`needs_sync` 是 `False`；但 `sync_surplus` 仍存著兩個全零的陣列。builder 把這種 `add` 當成普通的 op 複製（第 12 章）。

```python
class Two(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(2, 2, 3, padding=1)
        self.b = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return self.a(x) + self.b(x)

gm, infos = classify(Two().eval(), torch.randn(1, 2, 30))
an = analyze(gm, infos)
print(an.infos["add"].needs_sync, {k: int(v.max()) for k, v in an.infos["add"].sync_surplus.items()}, [s.name for s in an.state_specs])
```

```
False {'a': 0, 'b': 0} ['s0_a_fifo', 's1_b_fifo']
```
</details>

**E3.** 用 batch 3 的範例輸入 `torch.randn(3, 1, 256)` 分析 CRNN。每個 state 的 `frame_numel` 與 steady bytes 會變成多少？keeping buffer 呢？

<details><summary>參考解答</summary>

`frame_numel` 包含範例 batch（§1.5），所以都乘 3：`c1` FIFO `1 × 3 = 3`、其他有時間維的 state `8 × 3 = 24`。steady bytes：`4·3·4 = 48`、`2·24·4 = 192`、`1·24·4 = 96`、pool `0`；GRU 的 `h` 以 `example_batch = 3` 代入 `'B'`：`1·3·16·4 = 192`。總和 `528`；max 再加上 pool 的 1 幀 `24·4 = 96`，是 `624`。

```python
gm, infos = classify(CRNN().eval(), torch.randn(3, 1, 256))
an = analyze(gm, infos)
print([(s.name, s.frame_numel, s.bytes_steady) for s in an.state_specs], an.keeping_bytes_steady, an.keeping_bytes_max)
```

```
[('s0_c1_fifo', 3, 48), ('s1_c2_fifo', 24, 192), ('s2_add_sync_relu', 24, 96), ('s3_pool_fifo', 24, 0), ('s4_gru_h', 0, 192)] 528 624
```

state 的 shape 仍是 `('B', …)` 的符號形式；報表的 bytes 只是以範例 batch 計算的一個數字，實際執行時可以用別的 batch 大小建立 state（`tests/test_rnn.py:59`）。
</details>

**E4.** `convt_k_lt_s`（`model_zoo/upsample.py:25-27`）是 `ConvTranspose1d(k=2, s=3) → ReLU → ConvTranspose1d(k=1, s=2)`，兩層都沒有 padding。預測兩層的 state。

<details><summary>參考解答</summary>

兩層都是 `k < s`：第一層 `tau = 0`、`D = 0 + (3 − 2) = 1`、`h = 1`；第二層 `tau = 0`、`D = 0 + (2 − 1) = 1`、`h = 1`。每層都有一個 0 幀的 `tail`（一定建立）與一個 1 幀的 `hold`（扣住最後一個輸入幀後面那個 offline 不要的空位，第 5 章 §1.2），`p = 0` 所以沒有 `drop`。

```python
e = by_name("convt_k_lt_s")
gm, infos = classify(e.build().eval(), e.example_input())
an = analyze(gm, infos)
print([(s.name, s.role, s.init_frames, s.steady_frames, s.max_frames) for s in an.state_specs])
```

```
[('s0_body_0_tail', 'tail', 0, 0, 0), ('s1_body_0_hold', 'hold', 0, 1, 1), ('s2_body_2_tail', 'tail', 0, 0, 0), ('s3_body_2_hold', 'hold', 0, 1, 1)]
```
</details>

## 下一章

[第 12 章 — Builder I：基礎機制、window 與 sync](ch12_builder_window_and_sync_zh.md)：本章的 state spec 與幀數規則如何變成 `forward_gm` 與 `flush_gm` 裡的 `cat → 計算 → narrow` 子圖。
