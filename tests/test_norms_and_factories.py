"""`*_like` factories, GroupNorm / InstanceNorm on the batch dim, and parametrizations (weight_norm) on both paths.

The zoo entries in model_zoo/norms_and_factories.py already stream every one of these exactly (test_model_zoo.py,
test_export.py); what is here is what a zoo entry cannot say: the handler chosen, the message, the caller's model untouched.
"""
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, export_for_streaming, streamize
from streamization import registry as R
from streamization.export import bake_parametrizations

wn = nn.utils.parametrizations.weight_norm


def _fn(target):
    return R.REGISTRY.function_table().get(target)


# --------------------------------------------------------------------------------------
# 1. zeros_like & co
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("f", [torch.zeros_like, torch.ones_like, torch.full_like])
def test_like_factories_resolve_to_pointwise(f):
    h = _fn(f)
    assert h is not None and h.__qualname__.replace("_", "") == "elementwisespec"


def test_zeros_like_of_a_conv_output_carries_its_lookahead():
    """z = zeros_like(conv(x)) has the conv's time axis, so adding it to x aligns the two like any residual."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(2, 2, 5, padding=2)

        def forward(self, x):
            return x + torch.zeros_like(self.conv(x))
    res, err = assert_streams_equal(M().eval(), torch.randn(1, 2, 40))
    assert err < 1e-9 and res.analysis.lookahead == 2


# --------------------------------------------------------------------------------------
# 5. GroupNorm / InstanceNorm: streamable iff time is the batch dim
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("m", [nn.GroupNorm(2, 4), nn.InstanceNorm1d(4), nn.InstanceNorm2d(4)],
                         ids=lambda m: type(m).__name__)
def test_norm_modules_are_no_longer_forbidden(m):
    h = R.REGISTRY.lookup_module(m)
    assert h is not None and "forbidden" not in h.__qualname__.replace("_", "").lower()


@pytest.mark.parametrize("build", [lambda: nn.GroupNorm(2, 4), lambda: nn.InstanceNorm1d(4)], ids=["GroupNorm", "InstanceNorm"])
def test_norm_over_time_still_rejected_and_says_how_to_fix_it(build):
    m = nn.Sequential(nn.Conv1d(4, 4, 3, padding=1), build()).eval()
    with pytest.raises(UnsupportedOpError, match="batch dim"):
        streamize(fx.symbolic_trace(m), torch.randn(1, 4, 20))


def test_functional_group_norm_over_time_rejected():
    class M(nn.Module):
        def forward(self, x):
            return F.group_norm(x, 2)
    with pytest.raises(UnsupportedOpError, match="GroupNorm normalises over time"):
        streamize(fx.symbolic_trace(M()), torch.randn(1, 4, 20))


def test_groupnorm_on_folded_frames_is_pointwise_in_time():
    """Each frame is normalised alone, so a frame's output cannot depend on its neighbours: no lookahead added by the norm."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.GroupNorm(2, 4)

        def forward(self, x):                                    # (B, C, T, F)
            B, C, T, Fq = x.shape
            y = x.permute(0, 2, 1, 3).reshape(B * T, C, Fq)
            return self.norm(y).reshape(B, T, C, Fq).permute(0, 2, 1, 3)
    res, err = assert_streams_equal(M().eval(), torch.randn(2, 4, 24, 6), time_dim=2)
    assert err < 1e-9 and res.analysis.lookahead == 0 and res.min_hop == 1


# --------------------------------------------------------------------------------------
# 6. parametrizations
# --------------------------------------------------------------------------------------


def _wn_model():
    return nn.Sequential(wn(nn.Conv1d(2, 4, 3, padding=1)), nn.ReLU(), wn(nn.ConvTranspose1d(4, 2, 4, stride=2, padding=1))).eval()


def test_bake_parametrizations_matches_and_leaves_the_callers_model_alone():
    m = _wn_model()
    baked = bake_parametrizations(m)
    x = torch.randn(1, 2, 16)
    torch.testing.assert_close(baked(x), m(x))
    assert not hasattr(baked[0], "parametrizations")
    assert hasattr(m[0], "parametrizations"), "the caller's model was modified"


def test_bake_parametrizations_is_a_no_op_without_them():
    m = nn.Sequential(nn.Conv1d(2, 2, 3)).eval()
    assert bake_parametrizations(m) is m


def test_export_for_streaming_folds_weight_norm_into_the_graph():
    m = _wn_model()
    gm = export_for_streaming(m, torch.randn(2, 2, 32))
    assert not any("weight_norm" in str(n.target) for n in gm.graph.nodes)
    assert hasattr(m[0], "parametrizations")
    _, err = assert_streams_equal(gm, torch.randn(2, 2, 32), gm=gm, dtype=None)
    assert err < 1e-4


def test_self_exported_weight_norm_graph_streams():
    """torch.export by hand keeps `aten._weight_norm` (ops on the parameters, no time): the registry takes it."""
    m = _wn_model()
    x = torch.randn(2, 2, 32)
    dyn = ({0: torch.export.Dim.AUTO, 2: torch.export.Dim.AUTO},)
    ep = torch.export.export(m, (x,), dynamic_shapes=dyn)
    assert any("_weight_norm" in str(n.target) for n in ep.graph.nodes)
    _, err = assert_streams_equal(ep.module(), x, gm=ep.module(), dtype=None)
    assert err < 1e-4


def test_weight_norm_streams_from_a_plain_module():
    """streamize(nn.Module) already worked: a convolution is a leaf, the parametrization runs inside it."""
    _, err = assert_streams_equal(_wn_model(), torch.randn(1, 2, 32))
    assert err < 1e-9
