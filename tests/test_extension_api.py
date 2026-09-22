"""The public extension API: registering an op of your own.

register_handler had no coverage at all before this file, and register_pointwise was only
exercised on a module type -- its string and function branches, and the tuple target, were
untested.
"""
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from streamization import Kind, UnsupportedOpError
from streamization.axis import classify_graph
from streamization.registry import (REGISTRY, const_spec, handler_for, register_handler,
                                    register_pointwise, scoped, single_time_input,
                                    window_spec)
from helpers import trace_with_leaves


class Weird(nn.Module):
    def forward(self, x):
        return x * 2


class Other(nn.Module):
    def forward(self, x):
        return x + 1


def _one_module(cls):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = cls()

        def forward(self, x):
            return self.w(x)
    return M()


# --------------------------------------------------------------------------------------
# register_pointwise
# --------------------------------------------------------------------------------------


def test_register_pointwise_unknown_module():
    gm = trace_with_leaves(_one_module(Weird), Weird)
    with pytest.raises(UnsupportedOpError, match="unknown module"):
        classify_graph(gm, torch.randn(1, 2, 10))
    with scoped():
        register_pointwise(Weird)
        infos = classify_graph(gm, torch.randn(1, 2, 10))
        assert infos["w"].spec.kind is Kind.POINTWISE


def test_register_pointwise_method_name():
    class M(nn.Module):
        def forward(self, x):
            return x.sinh()

    gm = fx.symbolic_trace(M())
    with pytest.raises(UnsupportedOpError, match="unknown method"):
        classify_graph(gm, torch.randn(1, 2, 10))
    with scoped():
        register_pointwise("sinh")
        infos = classify_graph(gm, torch.randn(1, 2, 10))
        assert infos["sinh"].spec.kind is Kind.POINTWISE


def test_register_pointwise_function():
    class M(nn.Module):
        def forward(self, x):
            return torch.sinh(x)

    gm = fx.symbolic_trace(M())
    with pytest.raises(UnsupportedOpError, match="unknown function"):
        classify_graph(gm, torch.randn(1, 2, 10))
    with scoped():
        register_pointwise(torch.sinh)
        infos = classify_graph(gm, torch.randn(1, 2, 10))
        assert infos["sinh"].spec.kind is Kind.POINTWISE


def test_register_pointwise_tuple_of_module_types():
    """A tuple target is a module entry; it used to fall through to the function table."""
    with scoped():
        register_pointwise((Weird, Other))
        assert REGISTRY.lookup_module(Weird()) is not None
        assert REGISTRY.lookup_module(Other()) is not None


def test_register_pointwise_returns_its_target():
    with scoped():
        assert register_pointwise(Weird) is Weird


# --------------------------------------------------------------------------------------
# scoped
# --------------------------------------------------------------------------------------


def test_scoped_restores_every_table():
    before = (len(REGISTRY.functions), len(REGISTRY.methods), len(REGISTRY.modules))
    with scoped():
        register_pointwise(Weird)
        register_pointwise("sinh")
        register_pointwise(torch.sinh)
        assert (len(REGISTRY.functions), len(REGISTRY.methods), len(REGISTRY.modules)) != before
    assert (len(REGISTRY.functions), len(REGISTRY.methods), len(REGISTRY.modules)) == before
    assert REGISTRY.lookup_module(Weird()) is None


def test_scoped_restores_on_exception():
    before = len(REGISTRY.modules)
    with pytest.raises(RuntimeError):
        with scoped():
            register_pointwise(Weird)
            raise RuntimeError("boom")
    assert len(REGISTRY.modules) == before and REGISTRY.lookup_module(Weird()) is None


def test_scoped_nests():
    with scoped():
        register_pointwise(Weird)
        with scoped():
            register_pointwise(Other)
            assert REGISTRY.lookup_module(Other()) is not None
        assert REGISTRY.lookup_module(Other()) is None
        assert REGISTRY.lookup_module(Weird()) is not None
    assert REGISTRY.lookup_module(Weird()) is None


def test_re_registering_replaces_rather_than_shadows():
    """MODULE_TABLE.insert(0, ...) used to leave both entries in the table forever."""
    with scoped():
        n = len(REGISTRY.modules)
        h1, h2 = (lambda ctx: 1), (lambda ctx: 2)
        register_handler(Weird, h1)
        register_handler(Weird, h2)
        assert REGISTRY.lookup_module(Weird()) is h2
        assert len(REGISTRY.modules) == n + 1


# --------------------------------------------------------------------------------------
# register_handler / handler_for on a real op
# --------------------------------------------------------------------------------------


class CausalAvgPool1d(nn.Module):
    """Mean of the last k frames: left-padded, stride 1, no lookahead."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x):
        return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)


def causal_avg_spec(pl_override=None):
    def h(ctx):
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        k = ctx.module.k
        pl = k - 1 if pl_override is None else pl_override
        #                      t, k, s, d, pl, pr, pad_value, ki, compute
        return window_spec(ctx, t, k, 1, 1, pl, 0, 0.0, 0,
                           {"type": "pool_module", "kind": "avg", "nd": 1, "target": ctx.node.target})
    return h


class _Model(nn.Module):
    def __init__(self, k=4):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 3, padding=1)
        self.avg = CausalAvgPool1d(k)

    def forward(self, x):
        return torch.relu(self.avg(self.conv(x)))


def test_register_handler_window_op_end_to_end(streams_equal):
    """A user-registered WINDOW op, streamed and checked against offline."""
    torch.manual_seed(0)
    model = _Model().eval()
    gm = trace_with_leaves(model, CausalAvgPool1d)
    x = torch.randn(1, 2, 32)
    with pytest.raises(UnsupportedOpError, match="unknown module type CausalAvgPool1d"):
        classify_graph(gm, x)
    with scoped():
        # the module exposes only `k`; the pool_module recipe reads kernel_size/stride/padding
        CausalAvgPool1d.kernel_size = property(lambda s: s.k)
        CausalAvgPool1d.stride = property(lambda s: 1)
        CausalAvgPool1d.padding = property(lambda s: 0)
        try:
            register_handler(CausalAvgPool1d, causal_avg_spec())
            infos = classify_graph(gm, x)
            s = infos["avg"].spec
            assert (s.kind, s.k_eff, s.s, s.pl, s.pr) == (Kind.WINDOW, 4, 1, 3, 0)
            res, worst = streams_equal(model, x, hops=(1, 3, 8, 32), gm=gm)
            assert worst < 1e-5
            fifo = [st for st in res.state_specs if st.owner == "avg"][0]
            assert fifo.role == "fifo" and fifo.init_frames == 3
        finally:
            for n in ("kernel_size", "stride", "padding"):
                delattr(CausalAvgPool1d, n)


def test_handler_with_wrong_padding_is_caught_by_the_length_probe():
    """_check is the handler author's safety net: pl=0 predicts 29 frames, not 32."""
    from streamization.errors import AxisTrackingError

    gm = trace_with_leaves(_Model().eval(), CausalAvgPool1d)
    with scoped():
        register_handler(CausalAvgPool1d, causal_avg_spec(pl_override=0))
        with pytest.raises(AxisTrackingError, match="does not match the window rule"):
            classify_graph(gm, torch.randn(1, 2, 32))


def test_handler_for_decorator():
    with scoped():
        @handler_for(Weird)
        def h(ctx):
            return const_spec(ctx)
        assert REGISTRY.lookup_module(Weird()) is h
