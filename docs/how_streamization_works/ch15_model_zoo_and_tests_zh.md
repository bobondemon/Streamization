# 第 15 章 — Model zoo 與測試套件

[← 回大綱](table_of_content_zh.md) · English: [ch15_model_zoo_and_tests.md](ch15_model_zoo_and_tests.md) · 下一章：[第 16 章 — 案例：pre-trained Demucs dns48](ch16_case_study_demucs_dns48_zh.md)

## 目標

* 了解模型是怎麼進入回歸語料庫（regression corpus）的（`ZooEntry`、`register`、`by_name`、`ZooUnavailable`），以及 131 個模型各分類是為了什麼而存在。
* 看懂所有測試共用的那個等價性 oracle（`assert_streams_equal`）：試哪些 hop、隨機切塊怎麼抽、為什麼刻意包含空 chunk。
* 讀懂「有教學意義」的測試 —— 驗證公式而不只是驗證「能串流」的那些：閉式解 vs 模擬幀數、autograd 驗 receptive field、sync surplus、transposed-conv 全網格、隨機 DAG fuzzer、外部 receptive-field 參考表。
* 新增一個模型到 zoo，並看到測試套件自動納入它。

先備知識：[第 6 章](ch06_exact_fifo_semantics_zh.md)（幀數 `N(T)`、lookahead、flush）、[第 10](ch10_analysis_rf_pass_zh.md)–[11 章](ch11_analysis_counts_and_states_zh.md)（`S, a, b`、state 角色）、[第 14 章](ch14_runner_and_report_zh.md)（`verify_equivalence`）。

## 1. 觀念

### 1.1 一個 oracle，很多模型

這個 library 承諾的事只有一句話：*不論怎麼切塊，`cat(串流輸出 + flush) == offline`（allclose）且長度完全一致*。所以測試套件只有一個 oracle：`assert_streams_equal`，並用兩種方式餵它：一個固定的 **model zoo**（131 個具名模型，每個針對一種功能）和一個 **fuzzer**（隨機串接支援的 op）。另外有少數測試驗的是 *analysis* 而不是串流出來的數值 —— 那些正是教你公式的測試。

### 1.2 Zoo entry

Zoo 裡的一個模型是一個 `ZooEntry`：名字、在固定 seed 下建出 `eval()` module 的 `build()`、`example_input()` 工廠、時間軸 / batch 軸、tags，以及三個可選的旋鈕：

| 欄位 | 意義 | 誰在用 |
|---|---|---|
| `expect_error` | `streamize()` 必須丟出的例外（`UnsupportedOpError`、`AxisTrackingError`） | `test_zoo_model_errors` —— `unsupported.py` 的 26 個模型 |
| `hops` | 覆蓋預設 hop 集合（慢或大的模型） | 8 個影像 backbone（`[32, 64]`）、Demucs（`[256, 512, 257, 853]`） |
| `length_step` | 傳給 `streamize()`，給只在 `L0 + k·P` 長度合法的模型 | Demucs（`256`），第 16 章 |
| `batch_dim` | unbatched 輸入時為 `None` | `conv_unbatched`、`gru_unbatched` |

`register(...)` 把 `build` 包起來：先 `torch.manual_seed(0)`，最後 `.eval()`，然後把 entry 追加到全域的 `ZOO` list；import `model_zoo` 會 import 每個子模組，也就註冊了全部模型。`Seq` 是一個很薄的 `nn.Sequential` 包裝，node 名稱穩定（`body_0`、`body_1`、…）—— 需要用名字找 node 的測試都靠它。`ZooUnavailable` 由需要下載或需要可選套件的 `build()` 丟出；zoo 測試會把它轉成 `pytest.skip`。

### 1.3 Oracle：hop 集合與隨機切塊

`assert_streams_equal(model, x, ...)` 先 trace、streamize，然後對下列每個 hop 各呼叫一次 `verify_equivalence`（第 14 章）

```
{1, H, 2H, H + 1, L // 3, L}        H = min_hop, L = sequence length
```

—— 退化的 hop 1、最小 hop 與它的倍數（warm-up 後 shape 固定）、一個**非**倍數（shape 會變，第 6 章）、一個「大」hop、以及整條序列一次餵完 —— 接著再做 `n_random`（預設 2）組隨機切塊：chunk 大小從 `[0, 3H + 2]` 均勻抽，直到序列用完。大小 **0** 是合法的，而且是刻意抽的：空 chunk 必須讓所有 state 原封不動（第 13 章的 RNN gate），且只吐出已經確定的幀。函式回傳 result 與所有跑法中最差的 `max |stream − offline|`。

### 1.4 哪個測試教什麼

| 測試 | 驗什麼 | 章節 |
|---|---|---|
| `test_analysis.py:39` 閉式解 vs 模擬 | conv 鏈的 `N(T) = floor((T − 1 − b) / S) + 1` | ch06、ch11 |
| `test_analysis.py:164` autograd receptive field | `[j·S + a, j·S + b]` 等於 autograd 真正碰到的幀（整數 stride 路徑上是緊的，跨 convT / upsample 為 superset） | ch03、ch10 |
| `test_analysis.py:49` sync surplus | `c(x) + x` 的 identity 分支超前 1 幀 → 1 幀的 delay line | ch04、ch11 |
| `test_analysis.py:68` 分數 hop | conv(s=2) → convT(s=3) → conv(s=2)：`S = 1, 2, 2/3, 4/3`，`min_hop = 4`，每次呼叫幀數 `4, 2, 6, 3` | ch05 |
| `test_window.py:30` | 即使有 bias + ReLU，深層的 left padding 也必須維持為零 | ch06 |
| `test_window.py:53` | MaxPool 的 FIFO 以 `−inf` 初始化，不是 0 | ch06、ch11 |
| `test_window.py:85` | stride 2 再 stride 3 → `min_hop = 6`，warm-up 後 shape 固定 | ch05、ch06 |
| `test_convtranspose.py:10-23` | 完整 `(k, s, p, op, d)` 網格（offline 不合法的組合跳過） | ch11、ch13 |
| `test_rnn.py:35` | 四次 1 幀的呼叫進入 `k=5` 的 valid conv，GRU 收到 **0** 幀；hidden state 保持為零 | ch13 |
| `test_sync.py` | lookahead 不同時的 delay line、對齊時省略、三路 `cat`、crop + pad 混用、rank 不同 | ch04、ch12 |
| `test_inplace.py`、`test_property_inplace.py` | in-place 寫入不是精確串流就是被拒絕；對照基準是未改動的 module，不是 trace 出來的 graph | ch07、ch18 |
| `test_live_tensors.py` | `streamize` 之後，結果會跟著模型參數與 buffer 的更新，否則丟出 `StaleResultError` | ch07 |
| `test_report.py` | keeping bytes == 實測 state bytes；working buffer 的界；`MISALIGNED` 區塊 | ch14 |
| `test_fuzz.py:56` | 24 個 seed 的隨機鏈（層選單、追蹤 `S`、重試），誤差 `< 1e-4` | 全部 |
| `test_receptive_field_reference.py` | 8 個 backbone 與 google-research/receptive_field 相符；`resnet_v1_50` 的 autograd row | ch17 |
| `test_pretrained_demucs_dns48.py` | adapter == 原始模型、串流精確；沒有 `denoiser` 就 skip | ch16 |
| `test_pretrained_gtcrn.py` | GTCRN adapter 與官方程式碼逐 bit 相同、以 0 lookahead 精確串流，並與作者手寫的 `StreamGTCRN` 一致；沒有網路 / `einops` 就 skip | ch09 §2.7 |

## 2. 程式碼在哪裡

| 觀念 | 程式碼 | 備註 |
|---|---|---|
| zoo entry | `model_zoo/__init__.py:11-21` `ZooEntry` | `expect_error`、`batch_dim`、`hops`、`length_step` |
| 不可用時的保護 | `model_zoo/__init__.py:25` `ZooUnavailable` | 由 `build()` 丟出，變成 `pytest.skip` |
| 註冊 | `model_zoo/__init__.py:35-43` `register` | `seeded_build` 裡先 seed 再 `.eval()` |
| 查詢 | `model_zoo/__init__.py:46` `by_name` | `test_report.py`、`examples/rf_backbones.py` 使用 |
| 穩定名稱 | `model_zoo/__init__.py:53` `Seq` | node 為 `body_0`、`body_1`、… |
| 子模組 import | `model_zoo/__init__.py:68` | import 套件即註冊全部 156 個 |
| oracle | `tests/conftest.py:12-47` `assert_streams_equal` | hop 集合在第 37 行，隨機切塊在 39-46 行 |
| zoo 測試 | `tests/test_model_zoo.py:11`、`:24` | 76 個串流 + 23 個預期報錯 |
| 閉式解 | `tests/test_analysis.py:39-46` | `expected = floor((t − 1 − b)/S) + 1` |
| autograd RF | `tests/test_analysis.py:119-129`、`:164-181` | `empirical_dependencies`，`tight` 集合在第 174 行 |
| convT 網格 | `tests/test_convtranspose.py:10-23` | `GRID`，不合法組合 `pytest.skip` |
| fuzzer | `tests/test_fuzz.py:56-95`、`:99-116` | `random_model`，最多 20 次建構嘗試，24 個 seed |
| Demucs skip 保護 | `tests/test_pretrained_demucs_dns48.py:9`、`:21-25` | `importorskip`，`ZooUnavailable` → skip |

Entry 與它的註冊：

```python
# model_zoo/__init__.py:11-22
@dataclass
class ZooEntry:
    name: str
    build: Callable[[], nn.Module]          # returns an eval() module with a fixed seed
    example_input: Callable[[], torch.Tensor]
    time_dim: int = -1
    tags: set = field(default_factory=set)
    expect_error: Optional[type] = None     # exception type expected from streamize()
    batch_dim: Optional[int] = 0
    hops: Optional[list] = None             # override the default hop set (slow / large models)
    length_step: Optional[int] = None       # passed to streamize() for models valid only at L0 + k*P
    dtype: Optional[torch.dtype] = torch.float64   # dtype of the equivalence check; None = the model's own
```

```python
# model_zoo/__init__.py:35-44
def register(name: str, example_input, time_dim: int = -1, tags=(), expect_error=None, batch_dim=0, hops=None, length_step=None,
             dtype=torch.float64):
    def deco(build):
        def seeded_build():
            torch.manual_seed(0)
            return build().eval()
        ZOO.append(ZooEntry(name, seeded_build, example_input, time_dim, set(tags), expect_error, batch_dim, hops, length_step, dtype))
        return build
    return deco

```

完整的 oracle：

```python
# tests/conftest.py:12-47
def assert_streams_equal(model, x, time_dim=-1, hops=None, seed=0, rtol=None, atol=None, batch_dim=0, length_step=None,
                         n_random=2, gm=None, dtype=torch.float64):
    """Streamize `model` and check equivalence against offline for a set of hops and random chunkings.

    Pass `gm` when the model needs a custom tracer -- a registered leaf module would be
    traced through by symbolic_trace and never reach its handler.

    The check runs in `dtype` (float64 by default) on a copy of the model. Streaming only changes
    how the sequence is cut, so offline and streamed outputs differ by summation order alone; in
    float64 that is ~1e-15 relative, and the tight default tolerance leaves no room for a real bug
    (a lost state, an off-by-one frame) to hide below it. Pass dtype=None to keep the model's own
    (e.g. a model that hard-codes .float()); rtol/atol then default to float32-sized ones.
    """
    model = model.eval()
    gm = fx.symbolic_trace(model) if gm is None else gm
    if dtype is not None:
        gm = copy.deepcopy(gm).to(dtype)
        x = x.to(dtype) if x.is_floating_point() else x
    if rtol is None or atol is None:
        d_rtol, d_atol = (1e-9, 1e-10) if x.dtype == torch.float64 else (1e-5, 1e-6)
        rtol, atol = rtol if rtol is not None else d_rtol, atol if atol is not None else d_atol
    res = streamize(gm, x, time_dim, batch_dim=batch_dim, length_step=length_step)
    H = res.min_hop
    L = x.shape[time_dim if time_dim >= 0 else x.dim() + time_dim]
    if hops is None:
        hops = sorted({1, H, 2 * H, H + 1, max(1, L // 3), L})
    worst = verify_equivalence(gm, res, x, hops=hops, rtol=rtol, atol=atol)
    rng = random.Random(seed)
    for _ in range(n_random):
        sizes, rem = [], L
        while rem > 0:
            c = rng.randint(0, min(rem, 3 * H + 2))
            sizes.append(c)
            rem -= c
        worst = max(worst, verify_equivalence(gm, res, x, chunk_sizes=sizes, rtol=rtol, atol=atol))
    return res, worst
```

oracle 在模型的副本上以 float64 執行，容差為 `rtol=1e-9, atol=1e-10`。串流只改變序列的切法，正確的建構與 offline 只差在加總順序（float64 下約 1e-15 的相對誤差）；在 float32 下，50-200 層的 backbone 光靠這個就會飄 ~2e-6，固定的 `atol=1e-6` 分不出這和 bug 的差別。`verify_equivalence` 也會拒絕空測試：每個浮點輸出的峰值必須超過 `min_scale`（預設 `100 · atol`），因為 `allclose` 接受 `|a − b| ≤ atol + rtol·|b|`，遠小於 `atol` 的輸出跟任何東西比都會過，包括全 0 或錯位一幀。影像 backbone 會校準 BatchNorm 的尺度（`model_zoo/rf_backbones.py` 的 `calibrate_bn`）就是為了這道檢查：用 PyTorch 預設 init 時，mobilenet_v1 的輸出只有 ~1e-12。`forward` 寫死 dtype 的 entry 設 `dtype=None`，改用 float32 大小的容差。

兩個 zoo 測試依 `expect_error` 把 `ZOO` 分成兩組參數化：

```python
# tests/test_model_zoo.py:10-27
@pytest.mark.parametrize("entry", [e for e in ZOO if e.expect_error is None], ids=lambda e: e.name)
def test_zoo_model_streams_exactly(entry):
    torch.manual_seed(0)
    try:
        m = entry.build()
    except ZooUnavailable as e:
        pytest.skip(str(e))
    x = entry.example_input()
    res, err = assert_streams_equal(m, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                    length_step=entry.length_step, n_random=1 if entry.hops else 2, dtype=entry.dtype)
    assert err < 1e-4, err


@pytest.mark.parametrize("entry", [e for e in ZOO if e.expect_error is not None], ids=lambda e: e.name)
def test_zoo_model_errors(entry):
    m = entry.build()
    with pytest.raises(entry.expect_error):
        streamize(fx.symbolic_trace(m), entry.example_input(), entry.time_dim, batch_dim=entry.batch_dim)
```

閉式解檢查與 autograd 檢查，就是第 6 章 / 第 3 章的兩條公式變成 assertion：

```python
# tests/test_analysis.py:42-46
out = an.output_infos[0]
S, b = out.S, out.b
T = np.arange(an.T_max + 1)
expected = np.array([max(0, math.floor((t - 1 - b) / S) + 1) for t in T])
assert np.array_equal(out.counts, expected)
```

```python
# tests/test_analysis.py:174-181
tight = name in ("conv_stack", "asym_pad", "crop", "residual")
for j, d in deps.items():
    lo = math.ceil(j * S + a)
    hi = math.floor(j * S + b)
    expected = set(range(max(lo, 0), min(hi, L - 1) + 1))
    assert d <= expected, (name, j, d, expected)
    if tight and expected:
        assert min(d) == min(expected) and max(d) == max(expected), (name, j, d, expected)
```

Fuzzer 在 Python 端自己維護一個累積 stride `S`，這樣 transposed conv / upsample 只在「有東西可以上取樣」時才插入，而且鏈不會把 120 幀的輸入降取樣到什麼都不剩：

```python
# tests/test_fuzz.py:56-67 (excerpt)
def random_model(rng: random.Random, c: int = 3, depth: int = 6):
    mods = []
    S = 1                      # cumulative stride (input frames per frame)
    for _ in range(depth):
        kind = rng.choice(["conv", "conv", "pool", "branch", "causal", "crop", "act", "convt", "up", "gru"])
        if kind == "conv":
            k = rng.randint(1, 6)
            s = rng.choice([1, 1, 2, 3]) if S <= 8 else 1
            p = rng.randint(0, k)
            d = rng.choice([1, 1, 2])
            mods.append(nn.Conv1d(c, c, k, stride=s, padding=p, dilation=d))
            S *= s
```

`test_random_models`（`:99-116`）每個 seed 最多建 20 個候選，直到有一個 offline 能跑且至少 2 個輸出幀，再以 `seed=seed` 要求 oracle 的 `err < 1e-4`，所以隨機切塊也隨 seed 不同。

## 3. 手算範例

### 3.1 依檔案統計的語料庫

用 `len(ZOO)`，並依每個模型的 `build` 定義在哪個檔案分組。`register` 存進 `ZOO` 的是包過一層的 `seeded_build`，它的 closure 裡就是原本的 `build` 函式，而函式的 `__module__` 就是它所在的檔案：

```python
import collections
from model_zoo import ZOO
print("len(ZOO) =", len(ZOO))
per = collections.OrderedDict()
for e in ZOO:
    build = e.build.__closure__[0].cell_contents      # register() 包起來之前的原始 build
    mod = build.__module__.split(".")[-1]
    ok, err = per.get(mod, (0, 0))
    per[mod] = (ok + (e.expect_error is None), err + (e.expect_error is not None))
for mod, (ok, err) in per.items():
    print(f"{mod:18s} {ok + err:3d}  ok={ok} err={err}")
```

```
len(ZOO) = 156
conv                12  ok=12 err=0
pool                 6  ok=6 err=0
residual             9  ok=9 err=0
layout               9  ok=9 err=0
rnn                 10  ok=10 err=0
upsample            12  ok=12 err=0
speech               8  ok=8 err=0
unsupported         26  ok=0 err=26
pretrained_demucs    1  ok=1 err=0
pretrained_gtcrn     1  ok=1 err=0
rf_backbones         8  ok=8 err=0
dbmif                6  ok=3 err=3
norms_and_factories  8  ok=6 err=2
cumulative          18  ok=15 err=3
attention           12  ok=10 err=2
positions           10  ok=7 err=3
```

| 檔案 | # | 模型 —— 以及每個模型針對的那一件事 |
|---|---|---|
| `conv.py` | 12 | `conv_causal_tcn`（ConstantPad1d 因果 + dilation + residual）、`conv_noncausal_stack`（BatchNorm eval、GELU）、`conv_strided_dilated`（stride × dilation → `k_eff`）、`conv_k_lt_s`（`k < s` → `k_fwd`）、`conv_asymmetric_pad`（帶 `value` 的 `F.pad`）、`conv_same_padding`（`padding='same'` 的拆分）、`conv2d_time_h` / `conv2d_time_w`（時間在 H 或 W）、`conv2d_same_other_dim`（非時間軸上的 'same'）、`conv_functional`（`F.conv1d` 位置參數綁定）、`conv_unbatched`（`batch_dim=None`）、`conv_groups_depthwise`（groups） |
| `pool.py` | 6 | `maxpool_pad`（`−inf` FIFO）、`avgpool_stride`、`conv_pool_downsample`（`S = 8`）、`maxpool2d_time_h`、`pool_functional`、`maxpool_dilated_negative_input`（負值資料上的 dilated max pool） |
| `residual.py` | 9 | `residual_lookahead`（delay line）、`residual_causal_and_noncausal`（`MISALIGNED` 中心）、`residual_three_way`、`dense_concat`（沿 channel 的 `cat`）、`broadcast_constant_mul`（沿時間 broadcast 的常數）、`residual_strided_branches`（所有分支 `S` 相等）、`same_tensor_twice`（輸入去重）、`stack_branches`（`stack` + 非時間維的 reduction）、`unet_skip_1d`（nearest upsample + skip `cat`） |
| `layout.py` | 9 | `layout_channels_last_linear`（channel 上的 Linear / LayerNorm）、`layout_unsqueeze_conv2d`（合併非時間維的 reshape）、`layout_view_with_sizes`（`view(size(...))` → `rewrite_time_size`）、`layout_crop_causal_idiom`（`CROP_TAIL` / `CROP_HEAD`）、`layout_crop_head_and_tail_chain`（`rest_index`）、`layout_channel_slicing`、`layout_dtype_and_misc_methods`、`layout_time_first`（`time_dim=0, batch_dim=1`）、`layout_unflatten` |
| `rnn.py` | 10 | `gru_batch_first`、`lstm_time_first_2layers`、`rnn_tanh_returns_hn`（final state 當輸出）、`lstm_returns_state_tuple`、`gru_unbatched`、`lstm_constant_h0`（`get_attr` 的 h0）、`crnn`（第 1 章的範例）、`gru_after_valid_conv_warmup`（空 chunk 進 GRU）、`lstm_proj_residual`（`proj_size` + sync）、`gru_then_conv_then_lstm` |
| `upsample.py` | 12 | `convt_basic`、`convt_output_padding`、`convt_big_padding`（`hold` state）、`convt_k_lt_s`、`convt_dilated_groups`、`convt_no_bias_functional`、`convt2d_time_w`、`convt2d_time_h`、`upsample_nearest_x2_x3`（`nearest` 與 `nearest-exact`）、`upsample_functional_2d`、`unet_convt`（`test_report.py` 使用）、`autoencoder_pool_convt` |
| `speech.py` | 8 | `spectrogram_crnn`（Conv2d 前端，time = dim 2）、`tasnet_like_separator`（因果 TCN + mask + convT decoder）、`wavenet_gated`、`enhancement_encoder_decoder`（2-d map 上的 GRU bottleneck）、`vad_time_first`、`multi_rate_fusion`（rate 1、1/4 融合回 1）、`dual_path_rnn` 與 `framewise_fold_flatten`（把時間摺進 batch 維，給 intra-frame 的雙向 RNN） |
| `unsupported.py` | 26 | 每個被拒絕的模式各一個模型 —— 第 18 章的主題 |
| `pretrained_demucs.py` | 1 | `demucs_dns48_pretrained`（`hops`、`length_step`、`ZooUnavailable`）—— 第 16 章 |
| `pretrained_gtcrn.py` | 1 | `gtcrn_dns3_pretrained`（GTCRN，ICASSP 2024；STFT 上 `time_dim=2`，沒有網路時 `ZooUnavailable`） |
| `rf_backbones.py` | 8 | `alexnet_v2`、`vgg_16`、`mobilenet_v1`、`mobilenet_v1_075`、`resnet_v1_50/101/152/200`（`time_dim=2`、`hops=[32, 64]`）—— 第 17 章 |
| `dbmif.py` | 6 | `dbmif_stream`、`dbmif_stream_cumulative`、`dbmif_stream_ema`（結構忠實的 DBMIF backbone，隨機權重，及其因果 / running statistics 變體）；`dbmif_orig_reflect_pad`、`dbmif_orig_global_avg_pool`、`dbmif_orig_groupnorm` 必須被拒絕（`no_export`、`length_step` 倍數） |
| `norms_and_factories.py` | 8 | `like_factories`、`groupnorm_framewise`、`instancenorm_framewise`、`functional_norms_framewise`、`groupnorm_time_major`、`weight_norm_convs`；`bad_instancenorm_over_time`、`bad_functional_group_norm_over_time` 必須被拒絕 |
| `cumulative.py` | 18 | 沿時間的 running / sliding 統計：`cumsum_time`、`cumulative_mean(_2d)`、`cumulative_layernorm(_no_affine)`、`linear_scan_ops`、`ema(_2d)`、`sliding_stats_*`、`unfold_time_window`、`unfold_other_dim`、`tuple_reductions`（`Kind.SCAN` / `WINDOW`）；`bad_cumprod_over_time`、`bad_cumsum_over_folded_time`、`bad_nn_unfold` 必須被拒絕 |
| `attention.py` | 12 | 有界視窗 attention：`window_attention_causal`、`window_attention_lookahead`（殘差的 SYNC）、`window_attention_stack`（lookahead 相加）、`window_attention_after_conv`（時間軸經過 transpose）、`window_attention_function`；沒有幀間混合的融合 SDPA：`sdpa_over_frequency`（時間在 batch 維）、`sdpa_query_memory`（時間只在 query 軸）；帶狀 mask 的融合 SDPA，改寫成 `window_attention`：`sdpa_sliding_window`（conv 之後的 bool 視窗）、`sdpa_alibi_causal`（每個 head 的 float bias 與 `scale`）、`mha_time_major_banded`（把 `nn.MultiheadAttention` 的資料路徑寫開：out-projection 作用在 time-major 摺疊 `(T·B, E)` 上）；`bad_causal_sdpa`（cache 無上界）與 `bad_sdpa_block_mask`（不是帶狀）必須被拒絕 |
| `positions.py` | 10 | 改寫成 int64 幀計數器（`Kind.SCAN`）的絕對位置：`pos_sinusoidal_arange`、`pos_learned_table_after_conv`（切片的表，位置屬於一個有延遲的張量）、`pos_embedding_arange`、`pos_after_strided_conv`（計數器跑在一半的速率）、`rope_reference`、`rope_window_attention`（快取的是已旋轉的 key）、`rope_banded_sdpa`（旋轉角度和帶狀 mask 共用同一個 `arange`）；`bad_positional_arange_offset`、`bad_positional_table_offset`、`bad_relative_positions` 必須被拒絕 |

117 個模型要串流、39 個必須失敗，所以 `test_model_zoo.py` 產生 156 個測試；加上 `test_convtranspose.py` 的 161 個（159 個網格案例加 2 個其他測試）、重跑 zoo 的 export / PT2E / steady / lowering 測試與其他檔案，全套件共 2366 個測試（其中一個被 skip：一個模型把輸出 detach 掉的 empirical analysis 案例）：

```
$ .venv/bin/python -m pytest -p no:warnings
...
2365 passed, 1 skipped in 528.33s (0:08:48)
```

`pyproject.toml` 的 `addopts` 已經帶 `-q`；指令上再加一個 `-q` 會連最後這行摘要都省略。秒數依機器而定。各檔案的測試數（`pytest --collect-only -q`）：analysis 15、analysis_empirical 209、analysis_gaps 7、attention_prototype 3、axis 10、call_forms 139、constant_branches 26、convtranspose 161、copy_gaps 11、core_gaps 29、differential 1、ema_and_windows 95、error_paths 2、export 174、extension_api 12、fuzz 24、getitem_gaps 24、inplace 115、kwarg_forms 29、live_tensors 63、lowering 17、metamorphic 2、model_zoo 156、mutation_gaps_5 29、norms_and_factories 16、observer_inplace_gaps 4、positions 41、pretrained_demucs_dns48 3、pretrained_gtcrn 7、property_chunking 107、property_fuzz 1、property_inplace 1、pt2e 162、quant_handlers 11、quant_sync_gaps 6、receptive_field_reference 18、recipe_registry 6、registry 9、registry_tables 20、rejections_by_name 12、report 7、rnn 63、rnn_ops 13、scan 14、sdpa 15、sdpa_band 23、shape_gaps 37、smoke 2、state_specs 18、steady 241、subpixel 34、sync 5、time_major_fold 21、upsample 8、window 14、window_attention 74。`test_pretrained_demucs_dns48.py` 的 3 個測試需要 `denoiser` 套件，沒有安裝時整個檔案會被 skip。

### 3.2 親手重播有教學意義的測試

下面在小模型上重做其中四個測試，並印出它們比較的東西。先是閉式解與 autograd：

```python
import sys, math, random; sys.path.insert(0, "tests")
import numpy as np, torch, torch.nn as nn
from helpers import classify
from streamization.analysis import analyze
from model_zoo import Seq
from test_analysis import empirical_dependencies

# closed form vs simulation (test_analysis.py:39)
m = Seq(nn.Conv1d(2, 2, 5, stride=2, padding=2), nn.Conv1d(2, 2, 3, padding=1))
gm, infos = classify(m, torch.randn(1, 2, 100)); an = analyze(gm, infos)
out = an.output_infos[0]; S, b = out.S, out.b
T = np.arange(an.T_max + 1)
expected = np.array([max(0, math.floor((t - 1 - b) / S) + 1) for t in T])
print("S, b, T_max =", S, b, an.T_max)
print("counts[0:12] =", out.counts[:12].tolist())
print("closed[0:12] =", expected[:12].tolist(), "| equal everywhere:", np.array_equal(out.counts, expected))

# autograd empirical RF (test_analysis.py:119)
torch.manual_seed(0)
m = Seq(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)).eval()
x = torch.randn(1, 2, 48)
gm, infos = classify(m, x); an = analyze(gm, infos); out = an.output_infos[0]
print("a, b, S =", out.a, out.b, out.S)
deps = empirical_dependencies(m, x, 2, out.spec.out_time_dim)
for j in (0, 1, 5):
    lo, hi = math.ceil(j * out.S + out.a), math.floor(j * out.S + out.b)
    print(f"j={j}: autograd deps {sorted(deps[j])}  analysis [{max(lo, 0)}, {min(hi, 47)}]")
```

```
S, b, T_max = 2 4 64
counts[0:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4]
closed[0:12] = [0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4] | equal everywhere: True
a, b, S = -4 4 2
j=0: autograd deps [0, 1, 2, 3, 4]  analysis [0, 4]
j=1: autograd deps [0, 1, 2, 3, 4, 5, 6]  analysis [0, 6]
j=5: autograd deps [6, 7, 8, 9, 10, 11, 12, 13, 14]  analysis [6, 14]
```

對照第 6 章讀第一段：第一個輸出幀需要輸入到 `b = 4`，也就是 5 幀，所以 `N(5) = 1`；之後每 `S = 2` 個輸入多一幀。第二段是第 3 章的區間 `[2j − 4, 2j + 4]` 裁到序列範圍內 —— autograd 逐幀吻合（這個模型在 `tight` 集合裡）。再重播另外兩個：`c(x) + x` 的 sync surplus（`test_analysis.py:49`），以及 oracle 在 `L = 70, H = 2` 時會用的 hop 與一組隨機切塊（`conftest.py:40`、`:39-46`）：

```python
class Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(2, 2, 3, padding=1)
    def forward(self, x):
        return self.c(x) + x

gm, infos = classify(Res(), torch.randn(1, 2, 30)); an = analyze(gm, infos)
print({k: v[:9].tolist() for k, v in an.infos["add"].sync_surplus.items()}, [(s.name, s.steady_frames) for s in an.state_specs if s.role == "sync"])

H, L = 2, 70
print(sorted({1, H, 2 * H, H + 1, max(1, L // 3), L}))
rng = random.Random(0); sizes, rem = [], L
while rem > 0:
    c = rng.randint(0, min(rem, 3 * H + 2)); sizes.append(c); rem -= c
print(sizes, sum(sizes), sizes.count(0))
```

```
{'c': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'x': [0, 1, 1, 1, 1, 1, 1, 1, 1]} [('s1_add_sync_x', 1)]
[1, 2, 3, 4, 23, 70]
[6, 6, 0, 4, 8, 7, 6, 4, 7, 5, 3, 8, 1, 2, 1, 0, 2] 70 2
```

只要有一幀到達，identity 分支 `x` 就比 conv 分支超前一幀（從 `T = 1` 起 `surplus = 1`），所以 `add` 得到一條 1 幀的 delay line `s1_add_sync_x`（`steady_frames == 1`，與測試的 assertion 一致）。而 seed 0 的隨機切塊總和是 70，確實含有兩個空 chunk。

### 3.3 如何新增模型

1. 挑一個語料庫還沒涵蓋的功能，把 module 寫進對應的 `model_zoo/*.py`（或一個在 `model_zoo/__init__.py:68` 被 import 的新檔案）。若測試需要穩定的 node 名稱就用 `Seq`。
2. 加上 `@register(name, example_input_factory, time_dim=..., tags={...})`。unbatched 輸入加 `batch_dim=None`，預設 hop 集合太慢就給 `hops=[...]`，只接受 `L0 + k·P` 長度的模型給 `length_step=P`，需要下載權重就在 `build()` 裡丟 `ZooUnavailable`。
3. 跑整個套件之前先直接對它跑 oracle。這裡是一個新的組合 —— gated 因果 conv、`AvgPool1d(3, stride=3)`、GRU —— 從暫存檔檢查：

```python
import sys; sys.path.insert(0, "tests")
import torch, torch.nn as nn, torch.nn.functional as F
from conftest import assert_streams_equal

class GatedCausalPoolGRU(nn.Module):
    """causal gated conv (k=4, d=2) -> AvgPool1d(3, stride=3) -> GRU -> Linear"""
    def __init__(self, c=3, h=5):
        super().__init__()
        self.f = nn.Conv1d(c, h, 4, dilation=2)
        self.g = nn.Conv1d(c, h, 4, dilation=2)
        self.pool = nn.AvgPool1d(3, stride=3)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, 1)

    def forward(self, x):                                   # (B, C, T)
        y = F.pad(x, (6, 0))                                # (k-1)*d = 6 frames of causal padding
        y = torch.tanh(self.f(y)) * torch.sigmoid(self.g(y))
        y = self.pool(y)                                    # rate 1/3
        y, _ = self.gru(y.transpose(1, 2))
        return self.out(y).transpose(1, 2)                  # (B, 1, T/3)

torch.manual_seed(0)
m = GatedCausalPoolGRU().eval()
x = torch.randn(2, 3, 60)
res, err = assert_streams_equal(m, x, time_dim=-1, batch_dim=0)
print("min_hop =", res.min_hop, "| lookahead =", res.analysis.lookahead, "| rf =", res.analysis.receptive_field)
H, L = res.min_hop, x.shape[-1]
print("hops tried:", sorted({1, H, 2 * H, H + 1, max(1, L // 3), L}))
print("worst |stream - offline| =", f"{err:.2e}")
print("states:", [(s.owner, s.role, s.steady_frames) for s in res.state_specs])
```

```
min_hop = 3 | lookahead = 2.0 | rf = inf
hops tried: [1, 3, 4, 6, 20, 60]
worst |stream - offline| = 2.98e-08
states: [('pad', 'fifo', 0), ('f', 'fifo', 6), ('g', 'fifo', 6), ('pool', 'fifo', 0), ('gru', 'h', 0)]
```

相信這些數字之前先用第 10/11 章驗算：pool 的 `k = s = 3`，所以 `min_hop = 3`，lookahead 是 `k − 1 = 2`（因果 conv 沒有貢獻）；兩個 conv 各保留 `pl = 6` 幀的 FIFO；`pad` 與 `pool` 的 FIFO 在 steady state 是空的（`k_fwd = s`）；GRU 攜帶 `h`。這個模型在六個 hop 與兩組隨機切塊下都通過，誤差 `3e-8`。

4. 註冊它（`@register("gated_causal_pool_gru", randn(2, 3, 60), tags={"conv", "pool", "rnn", "causal"})`）之後，`tests/test_model_zoo.py` 會自動納入 —— 不用寫測試碼。用 `.venv/bin/python -m pytest -q -p no:logging -p no:warnings -k gated_causal` 可以單獨看它。（上面的暫存 module **沒有**加進 repo；它只是食譜。）

## 4. 練習

**E1.** `test_zoo_model_streams_exactly` 傳 `n_random=1 if entry.hops else 2`。為什麼給了 `hops` 就少做隨機切塊？而對 `resnet_v1_200` 的 `hops=[32, 64]`，oracle 實際做了什麼？

<details><summary>參考解答</summary>

`hops` 只在慢模型（影像 backbone、Demucs）上設定，每多跑一次都要好幾秒；一組隨機切塊仍然涵蓋空 chunk 與非倍數。給了 `hops=[32, 64]` 後固定集合 `{1, H, 2H, H+1, L//3, L}` 整個跳過（`conftest.py:39-40`），所以 `resnet_v1_200` 在 hop 32 與 64 各串流一次，再加一次 chunk 大小落在 `[0, 3·32 + 2]` 的隨機切塊。
</details>

**E2.** `test_convtranspose.py:10-11` 的網格過濾條件是 `op < s and op < d·(k−1)+1 or op == 0`。它編碼的是哪條 PyTorch 規則？為什麼測試還要把 offline 呼叫包在 `try / except RuntimeError` 裡？

<details><summary>參考解答</summary>

`output_padding` 必須小於 stride 或小於有效 kernel（`d·(k−1)+1`）—— 這是 PyTorch 自己對 `ConvTranspose1d` 的限制；過濾後剩 159 個組合。`try / except` 是防禦性的：若某組合的輸出長度 `(L−1)s − 2p + k_eff + op` 非正，offline 會報錯，測試就以 "invalid offline configuration" 跳過而不是失敗。對 23 幀的輸入，159 個沒有任何一個被跳過（逐一建構驗證過）；加上兩個非網格測試，這個檔案共收集 161 個測試。
</details>

**E3.** 把 `GatedCausalPoolGRU` 的 `AvgPool1d(3, stride=3)` 換成 `AvgPool1d(4, stride=3)`，先預測 `min_hop`、`lookahead` 與 pool 在 steady state 的 FIFO 幀數，再執行。

<details><summary>參考解答</summary>

`min_hop` 仍是 3（`S = 3`）；lookahead 變成 `k − 1 = 3` 幀。pool 的 FIFO：`k_fwd = 4`、`s = 3`、`pl = 0`，第 11 章的 WINDOW 規則給 `N(T) = max(0, (T − 4)//3 + 1)`、`frames = T − 3·N`；在 steady 點 `T = 3m` 得 `N = m − 1`、`frames = 3`（不是 `k − s = 1`，那是 `T = 3m + 1` 時的值）。實際執行印出 `min_hop = 3 | lookahead = 3.0` 與 `('pool', 'fifo', 3)`；conv 不變（各 `6` 幀）。
</details>

## 下一章

[第 16 章 — 案例：pre-trained Demucs dns48](ch16_case_study_demucs_dns48_zh.md)：在一個真實的 18.9 M 參數模型上使用 adapter 模式、`length_step`，以及報表裡的 latency、buffer 與 SNR。
