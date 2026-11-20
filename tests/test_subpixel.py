"""The sub-pixel rewrite of transposed convs, the time-interleave handler it relies on, and max_pool1d_as_2d."""
import itertools

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import ZOO, ZooUnavailable
from streamization import AxisTrackingError, Kind, export_for_streaming, streamize
from streamization.rewrite import maxpool1d_as_2d, subpixel_convtranspose
from streamization.runner import verify_equivalence


class _Wrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)


# --------------------------------------------------------------------------------------
# the rewrite is the same function
# --------------------------------------------------------------------------------------


def _grid_1d():
    for k, s, d, p, op, g in itertools.product([1, 2, 3, 4, 5, 7], [1, 2, 3, 4], [1, 2, 3], [0, 1, 2, 3], [0, 1, 2], [1, 2]):
        if op < max(s, d):
            yield k, s, d, p, op, g


@pytest.mark.slow   # ~3.5 s over the whole parameter grid
def test_subpixel_equals_convtranspose1d_on_the_grid():
    torch.manual_seed(0)
    n = 0
    for k, s, d, p, op, g in _grid_1d():
        m = _Wrap(nn.ConvTranspose1d(4, 6, k, stride=s, padding=p, output_padding=op, dilation=d, groups=g)).double()
        x = torch.randn(2, 4, 11, dtype=torch.float64)
        try:
            ref = m(x)
        except RuntimeError:                  # padding larger than the output: PyTorch rejects it too
            continue
        got = subpixel_convtranspose(m)(x)
        assert got.shape == ref.shape, (k, s, d, p, op, g)
        torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
        n += 1
    assert n > 600


@pytest.mark.parametrize("k, s, p, op", [((3, 4), (2, 2), (1, 1), (1, 0)), ((4, 3), (1, 3), (0, 1), (0, 2)),
                                         ((2, 5), (2, 1), (0, 2), (1, 0))])
def test_subpixel_equals_convtranspose2d(k, s, p, op):
    torch.manual_seed(0)
    m = _Wrap(nn.ConvTranspose2d(4, 6, k, stride=s, padding=p, output_padding=op, groups=2)).double()
    x = torch.randn(2, 4, 7, 9, dtype=torch.float64)
    torch.testing.assert_close(subpixel_convtranspose(m)(x), m(x), rtol=1e-12, atol=1e-12)


def test_functional_and_aten_forms_are_rewritten():
    class Fn(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 4, 4))
            self.b = nn.Parameter(torch.randn(4))

        def forward(self, x):
            return F.conv_transpose1d(x, self.w, self.b, stride=2, padding=1)

    m, x = Fn().double(), torch.randn(2, 3, 10, dtype=torch.float64)
    for gm in (subpixel_convtranspose(m), subpixel_convtranspose(torch.export.export(m, (x,)).module())):
        assert not any(n.op == "call_function" and "transpose" in str(n.target) for n in gm.graph.nodes)
        torch.testing.assert_close(gm(x), m(x), rtol=1e-12, atol=1e-12)


def test_original_model_is_not_modified():
    m = _Wrap(nn.ConvTranspose1d(3, 4, 4, stride=2, padding=1))
    gm = torch.fx.symbolic_trace(m)
    before = [n.name for n in gm.graph.nodes]
    subpixel_convtranspose(gm)
    assert [n.name for n in gm.graph.nodes] == before


# --------------------------------------------------------------------------------------
# the time interleave
# --------------------------------------------------------------------------------------


class _Interleave(nn.Module):
    """(B, s, C, T) phases -> (B, C, T*s), in one of three spellings."""

    def __init__(self, how):
        super().__init__()
        self.how = how
        self.c = nn.Conv1d(2, 6, 3, padding=1)

    def forward(self, x):
        y = self.c(x)
        B, T = y.size(0), y.size(2)
        y = y.view(B, 3, 2, T).permute(0, 2, 3, 1)        # (B, 2, T, 3)
        if self.how == "reshape":
            return y.reshape(B, 2, T * 3)
        if self.how == "flatten":
            return y.flatten(2)
        return torch.reshape(y, (B, 2, T * 3))


@pytest.mark.parametrize("how", ["reshape", "flatten", "torch.reshape"])
def test_time_interleave_is_an_upsample(how):
    m, x = _Interleave(how).double().eval(), torch.randn(2, 2, 20, dtype=torch.float64)
    res, _ = assert_streams_equal(m, x)
    kinds = {i.name: (i.spec.kind, i.spec.f) for i in res.analysis.analysis.infos.values()}
    assert (Kind.UPSAMPLE, 3) in kinds.values()
    assert res.analysis.analysis.output_infos[0].S == pytest.approx(1 / 3)


def test_time_interleave_after_export():
    m, x = _Interleave("reshape").eval(), torch.randn(2, 2, 20)
    gm = export_for_streaming(m, x)
    assert_streams_equal(gm, x, gm=gm, dtype=None)


def test_merging_time_with_outer_dims_is_still_rejected():
    class Outer(nn.Module):
        def forward(self, x):                             # (B, C, T) -> (B, C*T): time is the inner dim
            return x.flatten(1)

    with pytest.raises(AxisTrackingError):
        streamize(Outer(), torch.randn(2, 3, 20))


# --------------------------------------------------------------------------------------
# the zoo: rewritten transposed convs stream exactly, as the original model
# --------------------------------------------------------------------------------------

_CONVT = [e for e in ZOO if "convt" in e.tags and e.expect_error is None]


@pytest.mark.parametrize("entry", _CONVT, ids=lambda e: e.name)
def test_rewritten_zoo_model_streams_as_the_original(entry):
    try:
        m = entry.build()
    except ZooUnavailable as e:
        pytest.skip(str(e))
    x = entry.example_input()
    if entry.dtype is not None:
        m, x = m.to(entry.dtype), x.to(entry.dtype)
    sp = subpixel_convtranspose(m)
    kw = dict(time_dim=entry.time_dim, batch_dim=entry.batch_dim, length_step=entry.length_step)
    res, err = assert_streams_equal(sp, x, gm=sp, dtype=None, hops=entry.hops, n_random=1, **kw)
    # against the ORIGINAL model's offline output, not the rewritten one
    tol = dict(rtol=1e-9, atol=1e-10) if x.dtype == torch.float64 else {}
    assert verify_equivalence(m, res, x, hops=[res.min_hop], **tol) < 1e-4
    base = streamize(m, x, **kw)
    a, b = res.analysis.analysis.output_infos[0], base.analysis.analysis.output_infos[0]
    assert (res.min_hop, a.S, a.lookahead) == (base.min_hop, b.S, b.lookahead)
    assert not any(s.role == "tail" for s in res.state_specs)


# --------------------------------------------------------------------------------------
# max_pool1d -> max_pool2d
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("pool", [nn.MaxPool1d(2), nn.MaxPool1d(3, 1, 1), nn.MaxPool1d(3, 2, 1, dilation=2)],
                         ids=["k2", "k3s1p1", "dilated"])
def test_maxpool1d_as_2d_is_the_same_and_exports_dynamic(pool):
    m, x = _Wrap(pool).double(), torch.randn(2, 3, 30, dtype=torch.float64)
    torch.testing.assert_close(maxpool1d_as_2d(m)(x), m(x))
    gm = export_for_streaming(m.float(), x.float())
    ph = next(n for n in gm.graph.nodes if n.op == "placeholder")
    assert not isinstance(ph.meta["val"].shape[-1], int), "torch.export specialised the time length"
    assert_streams_equal(gm, x.float(), gm=gm, dtype=None)


# --------------------------------------------------------------------------------------
# the cost warning
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("k, s, d, extra, cause", [
    (4, 2, 1, None, None),                               # k a multiple of s: free
    (8, 4, 1, None, None),
    (3, 2, 1, "33%", "not a multiple of stride 2"),
    (5, 4, 1, "60%", "unequal numbers of taps [2, 1, 1, 1]"),
    (3, 2, 2, "100%", "phase(s) [1] of 2 receive no tap"),
])
def test_subpixel_cost_warning(k, s, d, extra, cause):
    import warnings
    from streamization.rewrite import SubpixelCostWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        subpixel_convtranspose(_Wrap(nn.ConvTranspose1d(4, 4, k, stride=s, dilation=d)))
    msgs = [str(w.message) for w in caught if issubclass(w.category, SubpixelCostWarning)]
    if extra is None:
        assert not msgs
    else:
        assert len(msgs) == 1 and extra in msgs[0] and cause in msgs[0] and "still exact" in msgs[0]


def test_streamize_leaves_float_transposed_convs_by_default():
    """Default: only quantized transposed convs are rewritten; a float model streams as before, silently."""
    import warnings

    m, x = _Wrap(nn.ConvTranspose1d(3, 4, 3, stride=2, padding=1)).eval(), torch.randn(2, 3, 20)   # k=3, s=2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = streamize(m, x)
    assert any(s.role == "tail" for s in res.state_specs)
    assert not [w for w in caught if "sub-pixel" in str(w.message)]
    forced = streamize(m, x, subpixel_convtranspose=True)
    assert not any(s.role == "tail" for s in forced.state_specs)
    assert verify_equivalence(m, forced, x, hops=[1, 3]) < 1e-5
