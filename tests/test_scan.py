"""cumsum along time (Kind.SCAN), CumulativeMean and CumulativeLayerNorm.

The zoo entries (model_zoo/cumulative.py) already check stream == offline on every path; what is here checks that the
offline value is the right one, plus what the analysis says about a scan and where it is refused.
"""
import math

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import CumulativeLayerNorm, CumulativeMean, Kind, UnsupportedOpError, streamize
from streamization import registry as R


class CumsumTime(nn.Module):
    def forward(self, x):
        return torch.cumsum(x, dim=-1)


def test_cumsum_over_time_is_a_scan_with_one_accumulator_frame():
    res = streamize(CumsumTime().eval(), torch.randn(2, 3, 32))
    (acc,) = res.state_specs
    assert acc.role == "acc" and acc.init_frames == 1 and acc.steady_frames == 1 and acc.init_value == 0.0
    assert acc.shape == ("B", 3, "T")
    assert res.min_hop == 1 and res.analysis.lookahead == 0
    assert math.isinf(res.analysis.receptive_field), "frame j depends on every frame before it"


def test_cumsum_over_time_streams_and_survives_empty_and_uneven_chunks():
    _, err = assert_streams_equal(CumsumTime().eval(), torch.randn(2, 3, 50), n_random=6)
    assert err < 1e-9


def test_cumsum_dtype_argument():
    class M(nn.Module):
        def forward(self, x):
            return torch.cumsum(x, dim=-1, dtype=torch.float64)
    res = streamize(M().eval(), torch.randn(1, 2, 24))
    assert res.state_specs[0].dtype == torch.float64
    _, err = assert_streams_equal(M().eval(), torch.randn(1, 2, 24), dtype=None)
    assert err < 1e-9


def test_cumsum_over_a_non_time_dim_is_still_pointwise():
    class M(nn.Module):
        def forward(self, x):
            return torch.cumsum(x, dim=1)
    res = streamize(M().eval(), torch.randn(1, 3, 20))
    assert not res.state_specs


@pytest.mark.parametrize("target", [torch.cumsum, "cumsum"], ids=["function", "method"])
def test_cumsum_resolves_to_the_scan_handler(target):
    tables = R.REGISTRY.function_table(), R.REGISTRY.method_table()
    h = (tables[0] if callable(target) else tables[1]).get(target)
    assert h is not None and h.__qualname__.replace("_", "") == "cumsum"


def test_other_scans_over_time_are_still_rejected():
    class M(nn.Module):
        def forward(self, x):
            return torch.cumprod(x, dim=-1)
    with pytest.raises(UnsupportedOpError, match="time axis"):
        streamize(fx.symbolic_trace(M()), torch.randn(1, 2, 20))


def test_the_accumulator_carries_the_lookahead_of_its_input_unchanged():
    m = nn.Sequential(nn.Conv1d(2, 2, 5, padding=2), CumulativeMean()).eval()
    res, err = assert_streams_equal(m, torch.randn(1, 2, 40))
    assert err < 1e-9 and res.analysis.lookahead == 2


# --------------------------------------------------------------------------------------
# the values
# --------------------------------------------------------------------------------------


def _stream(m, x, hop):
    res = streamize(m, x)
    out, runner = [], res.runner()
    for k in range(0, x.shape[-1], hop):
        out.append(runner.feed(x[..., k:k + hop]))
    out.append(runner.flush())
    return torch.cat([o for o in out if o.shape[-1]], dim=-1)


def test_cumulative_mean_is_the_running_mean():
    x = torch.randn(2, 3, 30, dtype=torch.float64)
    want = torch.stack([x[..., :j + 1].mean(dim=-1) for j in range(30)], dim=-1)
    m = CumulativeMean().eval()
    torch.testing.assert_close(m(x), want)
    torch.testing.assert_close(_stream(m, x, 4), want)
    torch.testing.assert_close(m(x)[..., 0], x[..., 0])           # the first frame is its own mean


def test_cumulative_mean_over_the_time_dim_of_a_2d_input():
    x = torch.randn(2, 3, 20, 5, dtype=torch.float64)
    want = torch.stack([x[:, :, :j + 1].mean(dim=2) for j in range(20)], dim=2)
    torch.testing.assert_close(CumulativeMean(dim=2)(x), want)


def _cln_reference(x, eps, weight, bias):
    """Conv-TasNet's cLN, one frame at a time: statistics over all channels of frames 0..j."""
    out = []
    for j in range(x.shape[-1]):
        seen = x[..., :j + 1]
        mean = seen.mean(dim=(1, 2), keepdim=True)
        var = ((seen - mean) ** 2).mean(dim=(1, 2), keepdim=True)
        out.append((x[..., j:j + 1] - mean) / torch.sqrt(var + eps))
    y = torch.cat(out, dim=-1)
    return y * weight + bias if weight is not None else y


@pytest.mark.parametrize("affine", [True, False])
def test_cumulative_layernorm_matches_the_definition(affine):
    torch.manual_seed(0)
    x = torch.randn(2, 6, 40, dtype=torch.float64) * 3 + 1
    m = CumulativeLayerNorm(6, eps=1e-8, affine=affine).double().eval()
    if affine:
        with torch.no_grad():
            m.weight.copy_(torch.randn(1, 6, 1))
            m.bias.copy_(torch.randn(1, 6, 1))
    want = _cln_reference(x, 1e-8, m.weight, m.bias)
    torch.testing.assert_close(m(x), want)
    torch.testing.assert_close(_stream(m, x, 3), want)


def test_cumulative_layernorm_frame_j_ignores_the_future():
    """Causality: changing frames after j leaves the outputs up to j alone -- unlike GroupNorm(1, C)."""
    m = CumulativeLayerNorm(4).eval()
    x = torch.randn(1, 4, 30)
    y = x.clone()
    y[..., 20:] += 5.0
    torch.testing.assert_close(m(x)[..., :20], m(y)[..., :20])
    g = nn.GroupNorm(1, 4).eval()
    assert not torch.allclose(g(x)[..., :20], g(y)[..., :20])


def test_float32_long_run_stays_close_to_offline():
    """A running sum over many frames accumulates rounding; a few thousand frames stay well inside 1e-4."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv1d(2, 2, 3, padding=1), CumulativeMean()).eval()
    x = torch.randn(1, 2, 3000)
    torch.testing.assert_close(_stream(m, x, 1), m(x), rtol=1e-4, atol=1e-4)
