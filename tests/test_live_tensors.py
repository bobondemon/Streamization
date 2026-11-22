"""After `streamize`, the result follows in-place updates of the model's parameters and buffers, or says it cannot.

The reference is the model itself, run after the update.
"""
from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
from torch import fx

import streamization
from streamization import StreamizationError, export_for_streaming, streamize
from streamization.runner import SteadyRunner

C, T = 4, 30
HOWS = ["module", "symbolic_trace", "export"]
STALE = "changed since"


def _given(model, x, how, time_dim=-1):
    if how == "symbolic_trace":
        return fx.symbolic_trace(model)
    if how == "export":
        return export_for_streaming(model, x, time_dim)
    return model


def _updated(model):
    """New weights through `load_state_dict`, the way a checkpoint or an EMA copy arrives."""
    new = copy.deepcopy(model.state_dict())
    for k, v in new.items():
        if v.is_floating_point():
            new[k] = v * 1.3 + 0.05
    model.load_state_dict(new)


def _assert_follows(res, graph, x, hop=7):
    with torch.no_grad():
        assert torch.allclose(res.runner().run(x, hop=hop), graph(x), rtol=1e-9, atol=1e-10)


class _Holder(nn.Module):
    def __init__(self, t):
        super().__init__()
        self.register_buffer("g", t)


class TopBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("g", torch.linspace(1, 2, C).view(1, C, 1))

    def forward(self, x):
        return x * self.g


class NestedBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sub = _Holder(torch.linspace(1, 2, C).view(1, C, 1))

    def forward(self, x):
        return x * self.sub.g


class TiedBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.linspace(1, 2, C).view(1, C, 1)
        self.a, self.b = _Holder(g), _Holder(g)

    def forward(self, x):
        return x * self.a.g + self.b.g


class BufferWeight(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.linspace(-1, 1, 3 * C * C).view(C, C, 3))

    def forward(self, x):
        return torch.conv1d(x, self.w, padding=1)


class BufferView(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("table", torch.linspace(1, 2, 2 * C))

    def forward(self, x):
        return x * self.table[:C].view(1, C, 1)         # evaluated at trace time, but a view: still live


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(C)

    def forward(self, x):
        return self.bn(x)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("build", [TopBuffer, NestedBuffer, TiedBuffer, BufferWeight, BufferView, Norm])
def test_the_stream_follows_load_state_dict(build, how):
    model, x = build().double().eval(), torch.randn(2, C, T, dtype=torch.float64)
    graph = _given(model, x, how)
    res = streamize(graph, x)
    _updated(model if how != "export" else graph)
    _assert_follows(res, graph if how != "module" else model, x)


def test_the_stream_follows_a_plain_tensor_attribute():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = torch.linspace(1, 2, C, dtype=torch.float64).view(1, C, 1)

        def forward(self, x):
            return x * self.g

    model, x = M().eval(), torch.randn(2, C, T, dtype=torch.float64)
    res = streamize(model, x)
    model.g.mul_(3)
    _assert_follows(res, model, x)


@pytest.mark.parametrize("how", HOWS)
def test_streamize_keeps_the_buffer_objects_of_the_model(how):
    class M(Norm):
        def __init__(self):
            super().__init__()
            self.register_buffer("g", torch.ones(1, C, 1))

        def forward(self, x):
            return super().forward(x) * self.g

    model, x = M().eval(), torch.randn(2, C, T)
    graph = _given(model, x, how)
    before = [(n, id(b)) for m in (model, graph) for n, b in m.named_buffers()]
    streamize(graph, x).export_steady(8)
    assert [(n, id(b)) for m in (model, graph) for n, b in m.named_buffers()] == before


def test_the_flush_and_the_steady_graph_follow_too():
    class M(BufferWeight):
        def forward(self, x):
            return super().forward(x) + 1

    model, x = M().double().eval(), torch.randn(2, C, 80, dtype=torch.float64)
    res = streamize(model, x)
    steady = res.export_steady(8)
    _updated(model)
    with torch.no_grad():
        want = model(x)
        assert torch.allclose(SteadyRunner(res, steady).run(x, hop=8), want)
        assert torch.allclose(res.runner().run(x, chunk_sizes=[80]), want)      # the flush emits the last frame


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("as_parameter", [False, True], ids=["buffer", "parameter"])
@pytest.mark.parametrize("cell", [nn.GRU, nn.LSTM])
def test_the_stream_follows_a_constant_initial_rnn_state(cell, as_parameter, how):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = cell(C, 5, batch_first=True)
            for name in ("h", "c") if cell is nn.LSTM else ("h",):
                t = torch.full((1, 2, 5), 0.2)
                if as_parameter:
                    setattr(self, name, nn.Parameter(t))
                else:
                    self.register_buffer(name, t)

        def forward(self, x):
            return self.rnn(x, (self.h, self.c) if cell is nn.LSTM else self.h)[0]

    model, x = M().double().eval(), torch.randn(2, T, C, dtype=torch.float64)
    graph = _given(model, x, how, time_dim=1)
    res = streamize(graph, x, time_dim=1)
    _updated(model if how != "export" else graph)
    assert not any(s.requires_grad for s in res.init_state())
    _assert_follows(res, graph if how != "module" else model, x)


# --- values that are computed once cannot follow: say so ----------------------------------------------------------------


class Derived(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.register_buffer("b", torch.full((1, C, 1), 1.7))
        self.register_buffer("s", torch.tensor(1.7))
        self.register_buffer("k", torch.tensor(3))

    def forward(self, x):
        return self.f(self, x)


def _set_item(m, x):
    t = torch.zeros(1, C, 1, dtype=torch.float64)
    t[:] = m.b
    return x * t


DERIVED = {
    "negated": (lambda m, x: x * (-m.b), "b"),
    "through_a_view": (lambda m, x: x * m.b.view(1, C, 1).exp(), "b"),
    "through_data": (lambda m, x: x * (m.b.data * 2), "b"),
    "copied_by_setitem": (_set_item, "b"),
    "float": (lambda m, x: x * float(m.s), "s"),
    "item": (lambda m, x: x * m.s.item(), "s"),
    "math": (lambda m, x: x * math.sqrt(m.s), "s"),
    "tolist": (lambda m, x: x * m.b.flatten().tolist()[0], "b"),
    "control_flow": (lambda m, x: x * 2 if m.s > 1 else x * 3, "s"),
    "index": (lambda m, x: x * len(range(m.k)), "k"),
}


@pytest.mark.parametrize("name", list(DERIVED))
def test_a_value_that_tracing_froze_is_reported_when_it_changes(name):
    f, buffer = DERIVED[name]
    model, x = Derived(f).double().eval(), torch.randn(2, C, T, dtype=torch.float64)
    res = streamize(model, x)
    _assert_follows(res, model, x)                # no false alarm while nothing has changed
    getattr(model, buffer).add_(2)
    with pytest.raises(StreamizationError, match=STALE) as err:
        res.runner()
    assert err.value.node == buffer
    if name != "control_flow":                    # (a new trace takes the other branch, which is as good)
        _assert_follows(streamize(model, x), model, x)


@pytest.mark.parametrize("f", [
    lambda m, x: x * m.b.expand(2, C, 1),
    lambda m, x: x * m.b.to(m.b.dtype).contiguous().detach(),
    lambda m, x: x * m.b + m.b.shape[1] + m.b.dim() + m.b.numel() + len(m.b),
    lambda m, x: x * m.b + torch.zeros_like(m.b) + m.b.new_ones(1, C, 1),
], ids=["expand", "same_tensor", "shape", "shape_only_factories"])
def test_reading_a_buffers_shape_or_viewing_it_freezes_nothing(f):
    model, x = Derived(f).double().eval(), torch.randn(2, C, T, dtype=torch.float64)
    res = streamize(model, x)
    model.b.add_(2)
    _assert_follows(res, model, x)


def test_an_unchanged_frozen_value_is_no_false_alarm():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("n", torch.tensor([float("nan"), float("inf"), 1.0, 2.0]).view(1, C, 1))

        def forward(self, x):
            return torch.nan_to_num(x * (self.n * 1))

    model = M().eval()
    res = streamize(model, torch.randn(2, C, T))
    res.runner()                                  # NaN == NaN
    model.double()
    res.runner()                                  # the same values in another dtype


@pytest.mark.parametrize("how", HOWS)
def test_changing_the_weights_of_a_subpixel_transposed_conv_is_reported(how):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.ConvTranspose1d(C, C, 4, 2, 1)

        def forward(self, x):
            return self.up(x)

    model, x = M().double().eval(), torch.randn(2, C, T, dtype=torch.float64)
    graph = _given(model, x, how)
    res = streamize(graph, x, subpixel_convtranspose=True)
    _updated(model if how != "export" else graph)
    with pytest.raises(StreamizationError, match=STALE):
        res.runner()
    _assert_follows(streamize(graph, x, subpixel_convtranspose=True), graph if how != "module" else model, x)


class BandedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = nn.Linear(C, C)
        self.slope = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):                               # (B, T, C)
        y = self.front(x)
        i = torch.arange(y.shape[1], device=x.device)
        d = (i[None, :] - i[:, None]).to(x.dtype)
        mask = (-self.slope * d.abs()).masked_fill((d > 0) | (d < -4), float("-inf"))
        q = y.unsqueeze(1)
        return nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask).squeeze(1)


@pytest.mark.parametrize("how", HOWS)
def test_changing_what_a_banded_mask_was_computed_from_is_reported(how):
    model, x = BandedAttention().double().eval(), torch.randn(2, T, C, dtype=torch.float64)
    graph = _given(model, x, how, time_dim=1)
    res = streamize(graph, x, time_dim=1)
    target = model if how != "export" else graph
    with torch.no_grad():
        for p in target.front.parameters() if how != "export" else [p for p in target.parameters() if p.dim()]:
            p.mul_(1.3)                           # the front end only gives the mask its length
    _assert_follows(res, graph if how != "module" else model, x)
    with torch.no_grad():
        next(p for p in target.parameters() if not p.dim()).add_(0.25)
    with pytest.raises(StreamizationError, match=STALE):
        res.runner()


# --- the probes leave no trace in what is now shared --------------------------------------------------------------------


class _LeafObservers(fx.Tracer):
    def is_leaf_module(self, m, name):
        return type(m).__name__.endswith("Observer") or super().is_leaf_module(m, name)


@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("per_channel", [False, True])
def test_export_steady_does_not_calibrate_the_observers(calibrated, per_channel):
    from torch.ao.quantization import MinMaxObserver, PerChannelMinMaxObserver

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.obs = PerChannelMinMaxObserver(ch_axis=1) if per_channel else MinMaxObserver()

        def forward(self, x):
            return self.obs(x) + 0

    model, x = M().eval(), torch.randn(2, C, T)
    if calibrated:
        model(x + 5)
    low, high = model.obs.min_val, model.obs.max_val
    want = low.clone(), high.clone()
    streamize(fx.GraphModule(model, _LeafObservers().trace(model)), x).export_steady(8)    # warms up on zeros
    assert model.obs.min_val is low and model.obs.max_val is high
    assert low.shape == want[0].shape and torch.equal(low, want[0]) and torch.equal(high, want[1])


def test_the_probes_do_not_advance_an_exported_counter():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("calls", torch.tensor(0))

        def forward(self, x):
            self.calls.add_(1)
            return x * 2

    x = torch.randn(2, C, T)
    gm = torch.export.export(M().eval(), (x,), dynamic_shapes=({2: torch.export.Dim.AUTO},)).module()
    calls = next(gm.buffers())
    before = int(calls)
    res = streamize(gm, x)
    res.export_steady(8)
    assert int(calls) == before
    res.runner().feed(x)
    assert int(calls) == before + 1               # the stream runs the model's own counter, once per call


def test_restoring_the_buffers_spares_untouched_ones_a_version_bump():
    model, x = TopBuffer(), torch.randn(2, C, T)
    w = nn.Parameter(torch.ones(1))
    loss = ((x * model.g) * w).sum()
    streamize(model, x)
    loss.backward()                               # would fail had the buffer been written


def test_buffers_that_a_probe_reassigns_or_resizes_are_restored_in_place():
    model = TopBuffer()
    g, want = model.g, model.g.clone()
    with streamization._buffers_preserved(model):
        model.g = torch.zeros(1)
    assert model.g is g and torch.equal(g, want)
    with streamization._buffers_preserved(model):
        model.g.resize_(7).fill_(3)
    assert model.g is g and torch.equal(g, want)
