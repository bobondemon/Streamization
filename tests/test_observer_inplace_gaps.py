"""Observer / FakeQuantize name checks and inplace-module copies, gaps found alive by the per-mutant harness."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import StreamizationError, streamize
from test_quant_handlers import _trace_with_leaves, _WithModule

pytest.importorskip("torch.ao.quantization")
from torch.ao.quantization import MinMaxObserver  # noqa: E402
from torch.ao.quantization.fake_quantize import FixedQParamsFakeQuantize  # noqa: E402
from torch.ao.quantization.observer import FixedQParamsObserver, PerChannelMinMaxObserver  # noqa: E402

C, T = 4, 30


def test_observers_off_the_time_axis_are_accepted():
    for obs in (PerChannelMinMaxObserver(ch_axis=0), MinMaxObserver()):
        model = _WithModule(obs).eval()
        gm = _trace_with_leaves(model, type(obs))
        assert_streams_equal(model, torch.randn(2, C, T), gm=gm)


def test_fixed_qparams_fake_quantize_is_accepted_with_its_observer_enabled():
    fq = FixedQParamsFakeQuantize(FixedQParamsObserver.with_args(scale=1 / 256, zero_point=0, dtype=torch.quint8,
                                                                  quant_min=0, quant_max=255))
    assert bool(fq.observer_enabled[0])
    model = _WithModule(fq).eval()
    gm = _trace_with_leaves(model, FixedQParamsFakeQuantize)
    assert_streams_equal(model, torch.randn(2, C, T), gm=gm, atol=1e-6)


# --- inplace modules ---------------------------------------------------------------------------------------------------------
class _InplaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(C, C, 3, padding=1)

    def forward(self, x):
        return self.conv2(self.act(self.conv(x)))


def _relu_modules(gm):
    return [m for m in gm.modules() if isinstance(m, nn.ReLU)]


def test_streaming_graphs_get_their_own_non_inplace_copy_of_an_inplace_module():
    x = torch.randn(2, C, T)
    gm = torch.fx.symbolic_trace(_InplaceNet().eval())
    res = streamize(gm, x)
    for g in (res.forward_gm, res.flush_gm):
        relus = _relu_modules(g)
        assert relus and all(m.inplace is False for m in relus)
    assert all(m.inplace is True for m in _relu_modules(gm))          # the caller's module is left alone
    assert_streams_equal(_InplaceNet(), x)


def test_modules_without_an_inplace_flag_are_shared_not_copied():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(C, C, 3, padding=1)
            self.act = nn.Tanh()

        def forward(self, x):
            return self.act(self.conv(x))

    gm = torch.fx.symbolic_trace(Net().eval())
    res = streamize(gm, torch.randn(2, C, T))
    for g in (res.forward_gm, res.flush_gm):
        acts = [m for m in g.modules() if isinstance(m, nn.Tanh)]
        assert acts and all(m is gm.act for m in acts)
