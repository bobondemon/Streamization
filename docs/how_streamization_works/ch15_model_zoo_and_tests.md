# Chapter 15 — The model zoo and the test suite

[← Table of contents](table_of_content.md) · 中文版：[ch15_model_zoo_and_tests_zh.md](ch15_model_zoo_and_tests_zh.md) · Next: [Chapter 16 — Case study: pre-trained Demucs dns48](ch16_case_study_demucs_dns48.md)

## Goal

* Know how a model gets into the regression corpus (`ZooEntry`, `register`, `by_name`, `ZooUnavailable`) and what the 131 models are for, category by category.
* Understand the single equivalence oracle every test uses (`assert_streams_equal`): which hops it tries, how the random chunkings are drawn, and why empty chunks are included on purpose.
* Read the *instructive* tests — the ones that check a formula rather than "it streams": closed form vs simulated counts, autograd receptive fields, sync surplus, the transposed-conv grid, the random-DAG fuzzer, the external receptive-field reference.
* Add a new model to the zoo and see it picked up by the suite.

Prerequisites: [ch06](ch06_exact_fifo_semantics.md) (counts `N(T)`, lookahead, flush), [ch10](ch10_analysis_rf_pass.md)–[ch11](ch11_analysis_counts_and_states.md) (`S, a, b`, state roles), [ch14](ch14_runner_and_report.md) (`verify_equivalence`).

## 1. Concept

### 1.1 One oracle, many models

Everything the library promises is one sentence: *for any chunking, `cat(stream outputs + flush) == offline` (allclose) with exact lengths*. The test-suite therefore has one oracle, `assert_streams_equal`, and two ways to feed it: a fixed **model zoo** (131 named models, each exercising one feature) and a **fuzzer** (random chains of supported ops). A few extra tests check the *analysis* rather than the streamed values — those are the ones that teach you the formulas.

### 1.2 The zoo entry

A zoo model is a `ZooEntry`: a name, a `build()` that returns an `eval()` module built under a fixed seed, an `example_input()` factory, the time / batch axes, tags, and three optional knobs:

| field | meaning | who uses it |
|---|---|---|
| `expect_error` | the exception `streamize()` must raise (`UnsupportedOpError`, `AxisTrackingError`) | `test_zoo_model_errors` — the 26 models of `unsupported.py` |
| `hops` | override the default hop set (slow or large models) | the 8 image backbones (`[32, 64]`), Demucs (`[256, 512, 257, 853]`) |
| `length_step` | passed to `streamize()` for models valid only at `L0 + k·P` | Demucs (`256`), ch16 |
| `batch_dim` | `None` for unbatched inputs | `conv_unbatched`, `gru_unbatched` |

`register(...)` wraps `build` so that `torch.manual_seed(0)` runs first and `.eval()` last, then appends the entry to the global `ZOO` list; importing `model_zoo` imports every sub-module, which registers everything. `Seq` is a thin `nn.Sequential` wrapper whose node names are stable (`body_0`, `body_1`, ...) — tests that look up a node by name rely on it. `ZooUnavailable` is raised by a `build()` that needs a download or an optional package; the zoo test turns it into a `pytest.skip`.

### 1.3 The oracle: hops and random chunkings

`assert_streams_equal(model, x, ...)` traces, streamizes, then calls `verify_equivalence` (ch14) once per hop in

```
{1, H, 2H, H + 1, L // 3, L}        H = min_hop, L = sequence length
```

— the degenerate hop 1, the minimal hop and a multiple of it (constant shapes after warm-up), a **non**-multiple (shapes vary, ch06), a "large" hop and the whole sequence in one call — and then `n_random` (default 2) random chunkings: chunk sizes drawn uniformly from `[0, 3H + 2]` until the sequence is used up. A size of **0** is legal and is drawn on purpose: an empty chunk must leave every state untouched (the RNN gate of ch13) and emit exactly the frames that were already determined. The function returns the result and the worst `max |stream − offline|` over all runs.

### 1.4 Which tests teach what

| test | what it checks | chapter |
|---|---|---|
| `test_analysis.py:39` closed form vs simulation | `N(T) = floor((T − 1 − b) / S) + 1` for conv chains | ch06, ch11 |
| `test_analysis.py:164` autograd receptive field | `[j·S + a, j·S + b]` equals the frames autograd actually touches (tight on integer-stride paths, superset across convT / upsample) | ch03, ch10 |
| `test_analysis.py:49` sync surplus | the identity branch of `c(x) + x` is 1 frame ahead → delay line of 1 frame | ch04, ch11 |
| `test_analysis.py:68` fractional hop | conv(s=2) → convT(s=3) → conv(s=2): `S = 1, 2, 2/3, 4/3`, `min_hop = 4`, per-call frames `4, 2, 6, 3` | ch05 |
| `test_window.py:30` | left padding must stay zero in deep layers even with bias + ReLU | ch06 |
| `test_window.py:53` | MaxPool FIFO is initialised with `−inf`, not 0 | ch06, ch11 |
| `test_window.py:85` | `min_hop = 6` for stride 2 then 3, and constant shapes after warm-up | ch05, ch06 |
| `test_convtranspose.py:10-23` | the full `(k, s, p, op, d)` grid (invalid offline configs skipped) | ch11, ch13 |
| `test_rnn.py:35` | four 1-frame calls into a `k=5` valid conv feed the GRU **0** frames; the hidden state stays zero | ch13 |
| `test_sync.py` | delay lines for different lookahead, elided when aligned, three-way `cat`, crop + pad mixes, rank mismatch | ch04, ch12 |
| `test_inplace.py`, `test_property_inplace.py` | in-place writes stream exactly or are refused; the reference is the untouched module, not its traced graph | ch07, ch18 |
| `test_live_tensors.py` | after `streamize` the result follows updates of the model's parameters and buffers, or raises `StaleResultError` | ch07 |
| `test_report.py` | keeping bytes == measured state bytes; working buffer bounds; `MISALIGNED` section | ch14 |
| `test_fuzz.py:56` | 24 seeds of random chains (layer menu, `S` tracking, retries), error `< 1e-4` | all |
| `test_receptive_field_reference.py` | 8 backbones match google-research/receptive_field; autograd rows of `resnet_v1_50` | ch17 |
| `test_pretrained_demucs_dns48.py` | adapter == original, streams exactly; skipped without `denoiser` | ch16 |
| `test_pretrained_gtcrn.py` | GTCRN adapter == the official code bit for bit, streams exactly with 0 lookahead, and matches the authors' hand-written `StreamGTCRN`; skipped without network / `einops` | ch09 §2.7 |

## 2. Where it lives in the code

| concept | code | note |
|---|---|---|
| zoo entry | `model_zoo/__init__.py:11-21` `ZooEntry` | `expect_error`, `batch_dim`, `hops`, `length_step` |
| unavailable guard | `model_zoo/__init__.py:25` `ZooUnavailable` | raised by `build()`, becomes `pytest.skip` |
| registration | `model_zoo/__init__.py:35-43` `register` | seeds + `.eval()` in `seeded_build` |
| lookup | `model_zoo/__init__.py:46` `by_name` | used by `test_report.py`, `examples/rf_backbones.py` |
| stable names | `model_zoo/__init__.py:53` `Seq` | nodes `body_0`, `body_1`, ... |
| sub-module import | `model_zoo/__init__.py:68` | importing the package registers all 156 |
| the oracle | `tests/conftest.py:12-47` `assert_streams_equal` | hop set line 37, random chunking lines 39-46 |
| zoo tests | `tests/test_model_zoo.py:11`, `:24` | 76 streamed + 23 expected errors |
| closed form | `tests/test_analysis.py:39-46` | `expected = floor((t − 1 − b)/S) + 1` |
| autograd RF | `tests/test_analysis.py:119-129`, `:164-181` | `empirical_dependencies`, `tight` set at line 174 |
| convT grid | `tests/test_convtranspose.py:10-23` | `GRID`, `pytest.skip` on invalid config |
| fuzzer | `tests/test_fuzz.py:56-95`, `:99-116` | `random_model`, 20 build attempts, 24 seeds |
| Demucs skip guard | `tests/test_pretrained_demucs_dns48.py:9`, `:21-25` | `importorskip`, `ZooUnavailable` → skip |

The entry and its registration:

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

The oracle, in full:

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

The oracle runs in float64 on a copy of the model, with `rtol=1e-9, atol=1e-10`. Streaming only changes how the sequence is cut, so a correct build differs from offline by summation order alone (~1e-15 relative in float64); in float32 a 50-200-layer backbone already drifts ~2e-6 that way, which a fixed `atol=1e-6` cannot tell from a bug. `verify_equivalence` also refuses a vacuous check: every floating output must peak above `min_scale` (default `100 · atol`), because `allclose` accepts `|a − b| ≤ atol + rtol·|b|`, and an output far below `atol` passes against anything, all zeros or a one-frame shift included. That guard is why the image backbones calibrate their BatchNorm scale (`calibrate_bn` in `model_zoo/rf_backbones.py`): with PyTorch's default init, mobilenet_v1 used to end at ~1e-12. An entry whose `forward` hard-codes a dtype sets `dtype=None` and gets float32-sized tolerances.

The two zoo tests are parametrised over `ZOO` split by `expect_error`:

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

The closed-form check and the autograd check are the two formulas of ch06 / ch03 turned into assertions:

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

The fuzzer keeps a Python-side cumulative stride `S` so that transposed convs / upsamples are only inserted when there is something to upsample, and so that the chain does not downsample the 120-frame input to nothing:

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

`test_random_models` (`:99-116`) builds up to 20 candidates per seed until one runs offline with at least 2 output frames, then demands `err < 1e-4` from the oracle with `seed=seed`, so the random chunkings differ per seed too.

## 3. Worked example

### 3.1 The corpus by file

Count with `len(ZOO)` and group the models by the file that defines each `build`. What `register` stores in `ZOO` is the wrapper `seeded_build`; its closure holds the original `build` function, whose `__module__` is the file it lives in:

```python
import collections
from model_zoo import ZOO
print("len(ZOO) =", len(ZOO))
per = collections.OrderedDict()
for e in ZOO:
    build = e.build.__closure__[0].cell_contents      # the original build, before register() wrapped it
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

| file | # | models — and the one thing each exercises |
|---|---|---|
| `conv.py` | 12 | `conv_causal_tcn` (ConstantPad1d causal + dilation + residual), `conv_noncausal_stack` (BatchNorm eval, GELU), `conv_strided_dilated` (stride × dilation → `k_eff`), `conv_k_lt_s` (`k < s` → `k_fwd`), `conv_asymmetric_pad` (`F.pad` with `value`), `conv_same_padding` (`padding='same'` split), `conv2d_time_h` / `conv2d_time_w` (time on H or W), `conv2d_same_other_dim` ('same' on the non-time axis), `conv_functional` (`F.conv1d` positional binding), `conv_unbatched` (`batch_dim=None`), `conv_groups_depthwise` (groups) |
| `pool.py` | 6 | `maxpool_pad` (`−inf` FIFO), `avgpool_stride`, `conv_pool_downsample` (`S = 8`), `maxpool2d_time_h`, `pool_functional`, `maxpool_dilated_negative_input` (dilated max pool on negative data) |
| `residual.py` | 9 | `residual_lookahead` (delay lines), `residual_causal_and_noncausal` (`MISALIGNED` centres), `residual_three_way`, `dense_concat` (`cat` on channels), `broadcast_constant_mul` (constants broadcast along time), `residual_strided_branches` (equal `S` on all branches), `same_tensor_twice` (deduplicated inputs), `stack_branches` (`stack` + reductions on non-time dims), `unet_skip_1d` (nearest upsample + skip `cat`) |
| `layout.py` | 9 | `layout_channels_last_linear` (Linear / LayerNorm on channels), `layout_unsqueeze_conv2d` (reshape merging non-time dims), `layout_view_with_sizes` (`view(size(...))` → `rewrite_time_size`), `layout_crop_causal_idiom` (`CROP_TAIL` / `CROP_HEAD`), `layout_crop_head_and_tail_chain` (`rest_index`), `layout_channel_slicing`, `layout_dtype_and_misc_methods`, `layout_time_first` (`time_dim=0, batch_dim=1`), `layout_unflatten` |
| `rnn.py` | 10 | `gru_batch_first`, `lstm_time_first_2layers`, `rnn_tanh_returns_hn` (final state as output), `lstm_returns_state_tuple`, `gru_unbatched`, `lstm_constant_h0` (`get_attr` h0), `crnn` (the ch01 example), `gru_after_valid_conv_warmup` (empty chunks into the GRU), `lstm_proj_residual` (`proj_size` + sync), `gru_then_conv_then_lstm` |
| `upsample.py` | 12 | `convt_basic`, `convt_output_padding`, `convt_big_padding` (`hold` state), `convt_k_lt_s`, `convt_dilated_groups`, `convt_no_bias_functional`, `convt2d_time_w`, `convt2d_time_h`, `upsample_nearest_x2_x3` (`nearest` and `nearest-exact`), `upsample_functional_2d`, `unet_convt` (used by `test_report.py`), `autoencoder_pool_convt` |
| `speech.py` | 8 | `spectrogram_crnn` (Conv2d front-end, time = dim 2), `tasnet_like_separator` (causal TCN + mask + convT decoder), `wavenet_gated`, `enhancement_encoder_decoder` (GRU bottleneck on a 2-d map), `vad_time_first`, `multi_rate_fusion` (rates 1, 1/4 fused back at 1), `dual_path_rnn` and `framewise_fold_flatten` (time folded into the batch dim for an intra-frame bidirectional RNN) |
| `unsupported.py` | 26 | every rejected pattern, one per model — the subject of ch18 |
| `pretrained_demucs.py` | 1 | `demucs_dns48_pretrained` (`hops`, `length_step`, `ZooUnavailable`) — ch16 |
| `pretrained_gtcrn.py` | 1 | `gtcrn_dns3_pretrained` (GTCRN, ICASSP 2024; `time_dim=2` on an STFT, `ZooUnavailable` without network) |
| `rf_backbones.py` | 8 | `alexnet_v2`, `vgg_16`, `mobilenet_v1`, `mobilenet_v1_075`, `resnet_v1_50/101/152/200` (`time_dim=2`, `hops=[32, 64]`) — ch17 |
| `dbmif.py` | 6 | `dbmif_stream`, `dbmif_stream_cumulative`, `dbmif_stream_ema` (a structure-faithful DBMIF backbone with random weights and its causal / running-statistics variants); `dbmif_orig_reflect_pad`, `dbmif_orig_global_avg_pool`, `dbmif_orig_groupnorm` must be rejected (`no_export`, `length_step` multiple) |
| `norms_and_factories.py` | 8 | `like_factories`, `groupnorm_framewise`, `instancenorm_framewise`, `functional_norms_framewise`, `groupnorm_time_major`, `weight_norm_convs`; `bad_instancenorm_over_time` and `bad_functional_group_norm_over_time` must be rejected |
| `cumulative.py` | 18 | running / sliding statistics over time: `cumsum_time`, `cumulative_mean(_2d)`, `cumulative_layernorm(_no_affine)`, `linear_scan_ops`, `ema(_2d)`, `sliding_stats_*`, `unfold_time_window`, `unfold_other_dim`, `tuple_reductions` (`Kind.SCAN` / `WINDOW`); `bad_cumprod_over_time`, `bad_cumsum_over_folded_time`, `bad_nn_unfold` must be rejected |
| `attention.py` | 12 | bounded-window attention: `window_attention_causal`, `window_attention_lookahead` (SYNC on the residual), `window_attention_stack` (lookaheads add), `window_attention_after_conv` (time axis through a transpose), `window_attention_function`; fused SDPA with no frame mixing: `sdpa_over_frequency` (time on a batch dim), `sdpa_query_memory` (time on the query axis only); fused SDPA with a banded mask, rewritten to `window_attention`: `sdpa_sliding_window` (a bool window after a conv), `sdpa_alibi_causal` (a per-head float bias and `scale`), `mha_time_major_banded` (`nn.MultiheadAttention`'s data path written out: the out-projection on the time-major fold `(T·B, E)`); `bad_causal_sdpa` (unbounded cache) and `bad_sdpa_block_mask` (not a band) must be rejected |
| `positions.py` | 10 | absolute positions rewritten into an int64 frame counter (`Kind.SCAN`): `pos_sinusoidal_arange`, `pos_learned_table_after_conv` (a sliced table, positions of a lagging tensor), `pos_embedding_arange`, `pos_after_strided_conv` (the counter at half rate), `rope_reference`, `rope_window_attention` (keys cached rotated), `rope_banded_sdpa` (the rotary angles and the band share one `arange`); `bad_positional_arange_offset`, `bad_positional_table_offset`, `bad_relative_positions` must be rejected |

117 models are streamed, 39 must fail. `test_model_zoo.py` therefore yields 156 tests; with the 161 of `test_convtranspose.py` (159 grid cases plus 2 other tests), the export / PT2E / steady / lowering suites that re-run the zoo, and the other files the suite has 2366 tests (one is skipped: an empirical-analysis case whose model detaches its output):

```
$ .venv/bin/python -m pytest -p no:warnings
...
2365 passed, 1 skipped in 528.33s (0:08:48)
```

The `addopts` of `pyproject.toml` already contain `-q`; adding another `-q` on the command line drops even this final summary line. The seconds depend on the machine. Tests per file (`pytest --collect-only -q`): analysis 15, analysis_empirical 209, analysis_gaps 7, attention_prototype 3, axis 10, call_forms 139, constant_branches 26, convtranspose 161, copy_gaps 11, core_gaps 29, differential 1, ema_and_windows 95, error_paths 2, export 174, extension_api 12, fuzz 24, getitem_gaps 24, inplace 115, kwarg_forms 29, live_tensors 63, lowering 17, metamorphic 2, model_zoo 156, mutation_gaps_5 29, norms_and_factories 16, observer_inplace_gaps 4, positions 41, pretrained_demucs_dns48 3, pretrained_gtcrn 7, property_chunking 107, property_fuzz 1, property_inplace 1, pt2e 162, quant_handlers 11, quant_sync_gaps 6, receptive_field_reference 18, recipe_registry 6, registry 9, registry_tables 20, rejections_by_name 12, report 7, rnn 63, rnn_ops 13, scan 14, sdpa 15, sdpa_band 23, shape_gaps 37, smoke 2, state_specs 18, steady 241, subpixel 34, sync 5, time_major_fold 21, upsample 8, window 14, window_attention 74. The tests of `test_pretrained_demucs_dns48.py` need the `denoiser` package; without it the whole file is skipped, and `test_pretrained_gtcrn.py` skips without network / `einops`.

### 3.2 The instructive tests, replayed by hand

The following re-does four of the tests on tiny models and prints what they compare. First the closed form and autograd:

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

Read the first block against ch06: the first output frame needs input up to `b = 4`, i.e. 5 frames, so `N(5) = 1`; then one more frame every `S = 2` inputs. The second block is ch03's interval `[2j − 4, 2j + 4]` clipped to the sequence — and autograd agrees frame for frame (this model is in the `tight` set). Now replay the other two: the sync surplus of `c(x) + x` (`test_analysis.py:49`), and the hops and one random chunking the oracle uses for `L = 70, H = 2` (`conftest.py:40`, `:39-46`):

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

The identity branch `x` is one frame ahead of the conv branch as soon as one frame has arrived (`surplus = 1` from `T = 1` on), so the `add` gets a 1-frame delay line `s1_add_sync_x` (`steady_frames == 1`, as the test asserts). And the seed-0 random chunking sums to 70 and really contains two empty chunks.

### 3.3 How to add a model

1. Pick the feature the corpus does not yet cover and write the module in the matching `model_zoo/*.py` (or a new file imported at `model_zoo/__init__.py:68`). Use `Seq` when tests will need stable node names.
2. Decorate it with `@register(name, example_input_factory, time_dim=..., tags={...})`. Add `batch_dim=None` for unbatched inputs, `hops=[...]` if the default set would be slow, `length_step=P` if the model only accepts `L0 + k·P`, and raise `ZooUnavailable` from `build()` if weights must be downloaded.
3. Run the oracle on it directly before running the suite. Here is a new combination — a gated causal conv, an `AvgPool1d(3, stride=3)` and a GRU — checked from a scratch file:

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

Sanity-check the numbers with ch10/ch11 before trusting them: the pool has `k = s = 3`, so `min_hop = 3` and the lookahead is `k − 1 = 2` (the causal conv contributes none); the two convs keep `pl = 6` frames of FIFO each; the `pad` and `pool` FIFOs are empty at steady state (`k_fwd = s`); the GRU carries `h`. The model passed all six hops and two random chunkings at `3e-8`.

4. Registering it (`@register("gated_causal_pool_gru", randn(2, 3, 60), tags={"conv", "pool", "rnn", "causal"})`) makes `tests/test_model_zoo.py` pick it up automatically — no test code to write. Run `.venv/bin/python -m pytest -q -p no:logging -p no:warnings -k gated_causal` to see it alone. (The scratch module above was **not** added to the repository; it is the recipe.)

## 4. Exercises

**E1.** `test_zoo_model_streams_exactly` passes `n_random=1 if entry.hops else 2`. Why fewer random chunkings when `hops` is given, and what does the oracle do with `hops=[32, 64]` for `resnet_v1_200`?

<details><summary>Answer</summary>

`hops` is only set for slow models (image backbones, Demucs), where each extra run costs seconds; one random chunking still covers empty chunks and non-multiples. With `hops=[32, 64]` the fixed set `{1, H, 2H, H+1, L//3, L}` is skipped entirely (`conftest.py:39-40`), so `resnet_v1_200` is streamed at hop 32, at hop 64, and once with random chunk sizes in `[0, 3·32 + 2]`.
</details>

**E2.** In `test_convtranspose.py:10-11` the grid filter is `op < s and op < d·(k−1)+1 or op == 0`. Which PyTorch rule does it encode, and why does the test still wrap the offline call in `try / except RuntimeError`?

<details><summary>Answer</summary>

`output_padding` must be smaller than either the stride or the effective kernel (`d·(k−1)+1`) — PyTorch's own constraint for `ConvTranspose1d`; the filter leaves 159 configurations. The `try / except` is defensive: a combination whose output length `(L−1)s − 2p + k_eff + op` is non-positive would raise offline and be skipped as "invalid offline configuration" instead of failing. For the 23-frame input none of the 159 is skipped (checked by building each one); together with the two non-grid tests the file collects 161 tests.
</details>

**E3.** Replace the `AvgPool1d(3, stride=3)` in `GatedCausalPoolGRU` by `AvgPool1d(4, stride=3)` and predict `min_hop`, `lookahead` and the pool's steady FIFO frames before running.

<details><summary>Answer</summary>

`min_hop` stays 3 (`S = 3`); lookahead becomes `k − 1 = 3` frames. The pool FIFO: with `k_fwd = 4`, `s = 3`, `pl = 0` the WINDOW rule of ch11 gives `N(T) = max(0, (T − 4)//3 + 1)` and `frames = T − 3·N`; at the steady points `T = 3m` this is `N = m − 1` and `frames = 3` (not `k − s = 1`, which is the value at `T = 3m + 1`). Running the variant prints `min_hop = 3 | lookahead = 3.0` and `('pool', 'fifo', 3)`; the convs are unchanged (`6` frames each).
</details>

## Next

[Chapter 16 — Case study: pre-trained Demucs dns48](ch16_case_study_demucs_dns48.md): the adapter pattern on a real 18.9 M-parameter model, `length_step`, and the reported latency, buffers and SNR.
