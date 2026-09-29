"""linear_scan / ExponentialMovingAverage, Tensor.unfold / SlidingWindowStat, and max / min / median (dim) results.

The zoo entries (model_zoo/cumulative.py) check stream == offline on every path; what is here checks the offline values are
the right ones, that the recurrence is stable over a long run, and where the ops are refused.
"""
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import (ExponentialMovingAverage, Kind, SlidingWindowStat, UnsupportedOpError, export_for_streaming,
                           linear_scan, streamize)
from streamization import registry as R


def _run_stream(m, x, hop):
    res = streamize(m, x)
    out, runner = [], res.runner()
    for k in range(0, x.shape[-1], hop):
        out.append(runner.feed(x[..., k:k + hop]))
    out.append(runner.flush())
    return torch.cat([o for o in out if o.shape[-1]], dim=-1), res


# --------------------------------------------------------------------------------------
# linear_scan
# --------------------------------------------------------------------------------------


def _naive_scan(x, decay, dim):
    x = x.movedim(dim, -1)
    out, s = torch.empty_like(x), torch.zeros_like(x[..., 0])
    for j in range(x.shape[-1]):
        s = decay * s + x[..., j]
        out[..., j] = s
    return out.movedim(-1, dim)


@pytest.mark.parametrize("T", [1, 7, 64, 65, 200])
@pytest.mark.parametrize("decay", [0.0, 0.5, 0.99, 1.0])
def test_linear_scan_matches_the_recurrence(T, decay):
    x = torch.randn(2, 3, T, dtype=torch.float64)
    torch.testing.assert_close(linear_scan(x, decay, -1), _naive_scan(x, decay, -1))
    torch.testing.assert_close(linear_scan(x, decay, 2), _naive_scan(x, decay, 2))


def test_linear_scan_with_decay_one_is_cumsum():
    x = torch.randn(2, 3, 50, dtype=torch.float64)
    torch.testing.assert_close(linear_scan(x, 1.0, -1), torch.cumsum(x, -1))


def test_linear_scan_gradient():
    x = torch.randn(2, 3, 70, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: linear_scan(t, 0.9, -1), (x,))


def test_linear_scan_survives_a_run_far_longer_than_any_decay_power_can_be_inverted():
    """The reason it is an op: `decay ** -j` would overflow float32 by j ~ 900 at decay 0.9; here 20000 frames are fine."""
    x = torch.randn(1, 2, 20000)
    y = linear_scan(x, 0.9, -1)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.double(), _naive_scan(x.double(), 0.9, -1), rtol=1e-4, atol=1e-4)


def test_linear_scan_takes_floating_point_only():
    with pytest.raises(Exception):
        linear_scan(torch.arange(10).reshape(1, 10), 0.5, -1)


@pytest.mark.parametrize("target", sorted(map(str, [torch.ops.streamization.linear_scan, torch.ops.streamization.linear_scan.default])))
def test_both_ways_fx_records_the_op_resolve_to_the_scan_handler(target):
    table = R.REGISTRY.function_table()
    op = {str(k): k for k in table}[target]
    assert table[op].__qualname__.replace("_", "") == "linearscan"


def test_linear_scan_is_a_scan_with_one_accumulator_frame_and_streams_empty_chunks():
    class M(nn.Module):
        def forward(self, x):
            return linear_scan(x, 0.8, -1)
    res, err = assert_streams_equal(M().eval(), torch.randn(2, 3, 60), n_random=6)
    (acc,) = res.state_specs
    assert err < 1e-9 and acc.role == "acc" and acc.steady_frames == 1
    assert res.analysis.lookahead == 0 and res.min_hop == 1


def test_linear_scan_over_channels_is_pointwise_in_time():
    class M(nn.Module):
        def forward(self, x):
            return linear_scan(x, 0.8, 1)
    assert not streamize(M().eval(), torch.randn(1, 4, 20)).state_specs


def test_exported_graph_keeps_the_time_axis_dynamic():
    """The fake kernel is why: torch.export of a python loop would bake the length in."""
    class M(nn.Module):
        def forward(self, x):
            return linear_scan(x, 0.8, -1)
    gm = export_for_streaming(M().eval(), torch.randn(2, 3, 30))
    assert any("linear_scan" in str(n.target) for n in gm.graph.nodes)
    assert gm(torch.randn(2, 3, 11)).shape[-1] == 11 and gm(torch.randn(2, 3, 57)).shape[-1] == 57


# --------------------------------------------------------------------------------------
# ExponentialMovingAverage
# --------------------------------------------------------------------------------------


def _ewm_reference(x, alpha, debias):
    """pandas' ewm: adjust=True weighs frame i by (1 - alpha)^(j - i) and normalises; the raw form keeps the recursion."""
    out, num, den, y = [], torch.zeros_like(x[..., 0]), 0.0, torch.zeros_like(x[..., 0])
    for j in range(x.shape[-1]):
        num = (1 - alpha) * num + x[..., j]
        den = (1 - alpha) * den + 1.0
        y = alpha * x[..., j] + (1 - alpha) * y
        out.append(num / den if debias else y)
    return torch.stack(out, dim=-1)


@pytest.mark.parametrize("debias", [True, False])
@pytest.mark.parametrize("alpha", [0.02, 0.3, 1.0])
def test_ema_matches_the_definition(alpha, debias):
    x = torch.randn(2, 3, 90, dtype=torch.float64)
    m = ExponentialMovingAverage(alpha, debias=debias)
    want = _ewm_reference(x, alpha, debias)
    torch.testing.assert_close(m(x), want)
    stream, _ = _run_stream(m.eval(), x, 4)
    torch.testing.assert_close(stream, want)


def test_ema_debias_first_frame_is_the_frame_and_raw_first_frame_is_alpha_times_it():
    x = torch.randn(1, 2, 10, dtype=torch.float64)
    torch.testing.assert_close(ExponentialMovingAverage(0.1)(x)[..., 0], x[..., 0])
    torch.testing.assert_close(ExponentialMovingAverage(0.1, debias=False)(x)[..., 0], 0.1 * x[..., 0])


def test_ema_alpha_one_is_the_identity():
    x = torch.randn(1, 2, 10, dtype=torch.float64)
    torch.testing.assert_close(ExponentialMovingAverage(1.0)(x), x)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.5])
def test_ema_rejects_a_bad_alpha(alpha):
    with pytest.raises(ValueError):
        ExponentialMovingAverage(alpha)


def test_ema_is_causal_and_trains():
    m = ExponentialMovingAverage(0.2)
    x = torch.randn(1, 2, 30, requires_grad=True)
    y = m(x)
    y[..., 10].sum().backward()
    assert x.grad[..., 11:].abs().sum() == 0 and x.grad[..., :11].abs().sum() > 0


# --------------------------------------------------------------------------------------
# Tensor.unfold, SlidingWindowStat
# --------------------------------------------------------------------------------------


def test_unfold_along_time_is_a_window_with_size_minus_one_history_frames():
    """The unfold has no padding of its own: it starts empty and holds size - 1 = 4 frames once running (init, steady) = (0, 4).
    The F.pad before it is the reverse, 4 frames of padding at the start and nothing after."""
    class M(nn.Module):
        def forward(self, x):
            return F.pad(x, (4, 0)).unfold(-1, 5, 1).sum(-1)
    res = streamize(fx.symbolic_trace(M().eval()), torch.randn(1, 2, 30))
    fifos = [s for s in res.state_specs if s.role == "fifo"]
    assert sorted((s.init_frames, s.steady_frames) for s in fifos) == [(0, 4), (4, 0)]


def test_unfold_with_a_step_streams_and_needs_a_step_multiple_hop():
    class M(nn.Module):
        def forward(self, x):
            return x.unfold(-1, 6, 3).amax(-1)
    res, err = assert_streams_equal(M().eval(), torch.randn(2, 3, 63))
    assert err < 1e-9 and res.min_hop == 3


def test_unfold_over_another_dim_is_a_layout_change():
    class M(nn.Module):
        def forward(self, x):                                       # (B, C, T, F)
            return x.unfold(3, 3, 1).sum(-1)
    res = streamize(fx.symbolic_trace(M().eval()), torch.randn(2, 3, 20, 8), time_dim=2)
    assert not res.state_specs and res.min_hop == 1


def test_the_im2col_ops_are_still_rejected():
    class M(nn.Module):
        def forward(self, x):
            return F.unfold(x, (3, 3), padding=(1, 1))

    for m in (nn.Unfold((3, 3), padding=(1, 1)), M()):
        with pytest.raises(UnsupportedOpError, match="unfold"):
            streamize(fx.symbolic_trace(nn.Sequential(m)), torch.randn(1, 2, 12, 6), time_dim=2)


def _naive_window_stat(x, stat, window, causal):
    T = x.shape[-1]
    left = window - 1 if causal else (window - 1) // 2
    out = []
    for j in range(T):
        lo, hi = max(0, j - left), min(T, j - left + window)
        seen = x[..., lo:hi]
        out.append({"mean": lambda s: s.mean(-1), "sum": lambda s: s.sum(-1), "max": lambda s: s.amax(-1), "min": lambda s: s.amin(-1),
                    "var": lambda s: s.var(-1, unbiased=False), "std": lambda s: s.std(-1, unbiased=False)}[stat](seen))
    return torch.stack(out, dim=-1)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("window", [1, 4, 7])
@pytest.mark.parametrize("stat", SlidingWindowStat.STATS)
def test_sliding_window_stat_matches_the_definition_including_partial_windows(stat, window, causal):
    x = torch.randn(2, 3, 30, dtype=torch.float64)
    m = SlidingWindowStat(stat, window, causal=causal).eval()
    want = _naive_window_stat(x, stat, window, causal)
    torch.testing.assert_close(m(x), want)
    stream, _ = _run_stream(m, x, 3)
    torch.testing.assert_close(stream, want)


def test_sliding_mean_divides_by_the_frames_that_exist_unlike_pad_plus_avg_pool():
    x = torch.ones(1, 1, 10, dtype=torch.float64)
    torch.testing.assert_close(SlidingWindowStat("mean", 4)(x), x)                       # all ones, at the start too
    biased = F.avg_pool1d(F.pad(x, (3, 0)), 4, 1)
    assert biased[..., 0].item() == 0.25                                                  # the hand-written form averages in zeros


def test_sliding_window_stat_lookahead_is_half_the_window_when_centred():
    for causal, want in ((True, 0), (False, 3)):
        res = streamize(SlidingWindowStat("mean", 6, causal=causal).eval(), torch.randn(1, 2, 40))
        assert res.analysis.lookahead == want


def test_sliding_window_stat_over_the_time_dim_of_a_2d_input():
    x = torch.randn(2, 3, 20, 5, dtype=torch.float64)
    m = SlidingWindowStat("var", 5, dim=2).eval()
    torch.testing.assert_close(m(x), _naive_window_stat(x.movedim(2, -1), "var", 5, True).movedim(-1, 2))


def test_sliding_window_stat_rejects_bad_arguments():
    with pytest.raises(ValueError):
        SlidingWindowStat("median", 4)
    with pytest.raises(ValueError):
        SlidingWindowStat("mean", 0)


# --------------------------------------------------------------------------------------
# max / min / median (dim) -> (values, indices)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("get", [lambda x: x.max(dim=1).values, lambda x: torch.min(x, 1)[0], lambda x: x.median(dim=1).values,
                                 lambda x: x.max(dim=1).indices.float(), lambda x: torch.max(x, 1)[1].float()],
                         ids=["max.values", "min[0]", "median.values", "max.indices", "max[1]"])
def test_tuple_returning_reductions_over_channels_stream(get):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x):
            return get(self.c(x))
    _, err = assert_streams_equal(M().eval(), torch.randn(2, 4, 30))
    assert err < 1e-9


def test_a_median_filter_from_unfold_streams_and_matches_torch():
    """Median over the last 5 frames (the start pads with zeros, so it is not a valid-frames median)."""
    class M(nn.Module):
        def forward(self, x):
            return F.pad(x, (4, 0)).unfold(-1, 5, 1).median(-1).values
    x = torch.randn(1, 2, 40, dtype=torch.float64)
    stream, _ = _run_stream(M().eval(), x, 1)
    torch.testing.assert_close(stream, M()(x))
    torch.testing.assert_close(stream[..., 10], x[..., 6:11].median(-1).values)


@pytest.mark.parametrize("op", [lambda x: x.max(dim=-1).values, lambda x: x.median(dim=-1).values], ids=["max", "median"])
def test_a_max_or_median_over_time_is_still_rejected(op):
    class M(nn.Module):
        def forward(self, x):
            return op(x)
    with pytest.raises(UnsupportedOpError, match="time axis"):
        streamize(fx.symbolic_trace(M()), torch.randn(1, 2, 20))


# --------------------------------------------------------------------------------------
# where things live
# --------------------------------------------------------------------------------------


def test_the_ops_package_is_the_home_of_the_model_side_ops_and_streamization_re_exports_them():
    import streamization
    import streamization.ops as ops

    names = ["CumulativeLayerNorm", "CumulativeMean", "ExponentialMovingAverage", "SlidingWindowStat", "linear_scan"]
    for n in names:
        assert getattr(streamization, n) is getattr(ops, n), n
        assert n in streamization.__all__ and n in ops.__all__
    for n in names[:-1]:                                     # a custom op object reports torch's module, so check the layers by theirs
        assert getattr(ops, n).__module__ == "streamization.ops.layers", n
    assert ops.linear_scan._init_fn.__module__ == "streamization.ops.linear_scan"


def test_importing_the_library_registers_the_custom_op():
    """The handler table needs the op object at import time, so `import streamization` is enough to have torch.ops.streamization.linear_scan."""
    assert hasattr(torch.ops.streamization, "linear_scan")
