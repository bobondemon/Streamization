"""Gaps in helpers, window / resample / recurrent handlers and the builder found alive by the per-mutant harness."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, streamize
from streamization.axis import classify_graph
from streamization.registry.handlers.helpers import bind_args, ntuple
from streamization.temporal import Kind

C, T = 4, 30


def _infos(model, x, batch_dim=0):
    return classify_graph(torch.fx.symbolic_trace(model), x, -1, batch_dim)


def _specs(model, x, prefix, batch_dim=0):
    return [i.spec for n, i in _infos(model, x, batch_dim).items() if n.startswith(prefix)]


class _Net(nn.Module):
    """conv -> f(self, y): `f` builds whatever the test is about on top of a time-carrying tensor."""

    def __init__(self, f, **mods):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        for k, v in mods.items():
            setattr(self, k, v)
        self.f = f

    def forward(self, x):
        return self.f(self, self.conv(x))


# --- ntuple / bind_args ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("v,n,want", [
    ([3], 1, (3,)), ([3], 2, (3, 3)), ((3,), 3, (3, 3, 3)), ((1, 2), 2, (1, 2)), ((1, 2, 3), 3, (1, 2, 3)),
    ((1, 2), 1, (1, 2)), (5, 1, (5,)), (5, 3, (5, 5, 5)),
])
def test_ntuple(v, n, want):
    assert ntuple(v, n) == want


def _ctx(args, kwargs=None):
    return SimpleNamespace(node=SimpleNamespace(args=args, kwargs=kwargs or {}))


def test_bind_args_positional_keyword_and_default():
    names = ["a", "b", "c"]
    assert bind_args(_ctx((1, 2, 3)), names, {}) == {"a": 1, "b": 2, "c": 3}
    assert bind_args(_ctx((1,), {"c": 9}), names, {"b": 7}) == {"a": 1, "b": 7, "c": 9}
    assert bind_args(_ctx((1, 2)), names, {"c": 5}) == {"a": 1, "b": 2, "c": 5}
    # `skip` positional arguments (the module's own input) come first
    assert bind_args(_ctx((10, 1, 2)), ["a", "b"], {}, skip=1) == {"a": 1, "b": 2}
    assert bind_args(_ctx((10, 1)), ["a", "b"], {"b": 4}, skip=1) == {"a": 1, "b": 4}
    assert bind_args(_ctx((10,)), ["a", "b"], {"a": 0}, skip=1) == {"a": 0}


# --- RNN over frames folded into the batch dim -----------------------------------------------------------------------
H = 2


def _rnn_over_freq(rnn):
    """(B, C, T) -> (B*T, C/H, H) rows, an RNN over the C/H axis for every frame, and back to (B, C, T)."""
    def f(m, y):
        z = y.permute(0, 2, 1).reshape(-1, C // H, H)
        return m.rnn(z)[0].reshape(y.shape[0], y.shape[2], -1).permute(0, 2, 1)
    return _Net(f, rnn=rnn)


@pytest.mark.parametrize("cls", [nn.GRU, nn.LSTM])
def test_rnn_over_folded_frames_is_pointwise_in_time(cls):
    net = _rnn_over_freq(cls(H, H, batch_first=True, bidirectional=True))
    x = torch.randn(2, C, T)
    assert_streams_equal(net, x)
    rnn = [i.spec for n, i in _infos(net, x).items() if n.startswith("rnn")][0]
    assert rnn.kind is Kind.POINTWISE and rnn.time_dim == 0 and rnn.out_time_dim == 0
    assert rnn.extra["folded"] is True
    assert rnn.extra["outputs"] == [0, (1, 1) if cls is nn.LSTM else 1]


def test_rnn_over_folded_frames_with_sequence_first_layout():
    def f(m, y):
        z = y.permute(0, 2, 1).reshape(-1, C // H, H).permute(1, 0, 2)          # (seq, B*T, H)
        o, _ = m.rnn(z)
        return o.permute(1, 0, 2).reshape(y.shape[0], y.shape[2], C).permute(0, 2, 1)
    assert_streams_equal(_Net(f, rnn=nn.GRU(H, H)), torch.randn(2, C, T))


def test_rnn_over_an_unbatched_folded_input_is_rejected():
    def f(m, y):
        z = y.permute(0, 2, 1).reshape(-1, C)                  # (B*T, C): an unbatched sequence of B*T steps
        return m.rnn(z)[0].reshape(y.shape[0], y.shape[2], C).permute(0, 2, 1)
    with pytest.raises(UnsupportedOpError, match="folded into the batch dim"):
        streamize(_Net(f, rnn=nn.GRU(C, C, batch_first=True)), torch.randn(2, C, T))


# --- elementwise / pointwise handlers ------------------------------------------------------------------------------
def test_a_constant_that_broadcasts_along_time_is_fine():
    assert_streams_equal(_Net(lambda m, y: y * m.w, w=nn.Parameter(torch.randn(C, 1))), torch.randn(2, C, T))


def test_stack_with_keyword_tensors():
    assert_streams_equal(_Net(lambda m, y: torch.stack(tensors=[y, y * 2], dim=1).sum(1)), torch.randn(2, C, T))


# --- window: pad -----------------------------------------------------------------------------------------------------
def test_pad_along_another_axis_leaves_the_time_axis_alone():
    # time is the second-to-last dim here, so a 2-element pad only touches the channels
    net = _Net(lambda m, y: F.pad(y.transpose(1, 2), (1, 2), value=0.5).transpose(1, 2))
    assert_streams_equal(net, torch.randn(2, C, T))
    spec = _specs(net, torch.randn(2, C, T), "pad")[0]
    assert (spec.pl, spec.pr) == (0, 0)


@pytest.mark.parametrize("name,f,value", [
    ("fn_default", lambda m, y: F.pad(y, (2, 1)), 0.0),
    ("fn_value", lambda m, y: F.pad(y, (2, 1), value=0.5), 0.5),
    ("constant_module", lambda m, y: m.p(y), 2.0),
    ("zero_module", lambda m, y: m.p(y), 0.0),
])
def test_constant_pad_spec(name, f, value):
    mods = {"constant_module": {"p": nn.ConstantPad1d((2, 1), 2.0)}, "zero_module": {"p": nn.ZeroPad1d((2, 1))}}.get(name, {})
    net = _Net(f, **mods)
    assert_streams_equal(net, torch.randn(2, C, T))
    spec = _specs(net, torch.randn(2, C, T), "p")[0]
    assert (spec.pl, spec.pr, spec.pad_value) == (2, 1, value)
    assert spec.extra["k"] == 1 and spec.extra["d"] == 1 and spec.k_eff == 1 and spec.s == 1


def test_dilated_conv_records_kernel_and_dilation():
    net = _Net(lambda m, y: m.dil(y), dil=nn.Conv1d(C, C, 3, dilation=2, padding=2))
    spec = _specs(net, torch.randn(2, C, T), "dil")[0]
    assert (spec.extra["k"], spec.extra["d"], spec.k_eff) == (3, 2, 5)


# --- resample --------------------------------------------------------------------------------------------------------
def test_convtranspose_spec_records_kernel_and_dilation():
    net = _Net(lambda m, y: m.ct(y), ct=nn.ConvTranspose1d(C, C, 3, stride=2, dilation=2))
    spec = _specs(net, torch.randn(2, C, T), "ct")[0]
    assert (spec.extra["k"], spec.extra["d"], spec.k_eff, spec.s) == (3, 2, 5, 2)
    fn = _Net(lambda m, y: F.conv_transpose1d(y, m.w, stride=2, dilation=2), w=nn.Parameter(torch.randn(C, C, 3)))
    spec = _specs(fn, torch.randn(2, C, T), "conv_transpose1d")[0]
    assert (spec.extra["k"], spec.extra["d"]) == (3, 2)


@pytest.mark.parametrize("f,ki,scale", [
    (lambda m, y: m.u(y), 0, 2),
    (lambda m, y: F.interpolate(y, scale_factor=3), 0, 3),
    (lambda m, y: F.interpolate(y, None, 2.0), 0, 2),
    (lambda m, y: F.interpolate(y, scale_factor=2, mode="nearest-exact"), 0, 2),
])
def test_upsample_spec_and_call_forms(f, ki, scale):
    net = _Net(f, u=nn.Upsample(scale_factor=2))
    assert_streams_equal(net, torch.randn(2, C, T))
    spec = _specs(net, torch.randn(2, C, T), "u" if "u" in net.f.__code__.co_names else "interpolate")[0]
    assert spec.kernel_index == ki and spec.f == scale


def test_upsample_along_the_second_spatial_axis():
    class Net2d(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 2, (1, 3), padding=(0, 1))
            self.u = nn.Upsample(scale_factor=(1, 2))

        def forward(self, x):
            return self.u(self.conv(x))
    x = torch.randn(2, 2, 5, T)
    assert_streams_equal(Net2d(), x)
    spec = _specs(Net2d(), x, "u")[0]
    assert spec.kernel_index == 1 and spec.f == 2


@pytest.mark.parametrize("scale,msg", [(2.5, "must be a positive integer"), (0.5, "must be a positive integer")])
def test_upsample_by_a_non_integer_time_factor_is_rejected(scale, msg):
    with pytest.raises(UnsupportedOpError, match=msg):
        streamize(_Net(lambda m, y: F.interpolate(y, scale_factor=scale)), torch.randn(2, C, T))
