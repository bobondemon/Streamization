"""The emit half of the extension API: a custom op's own recipe.

Before the recipe table this was impossible -- emit_window_compute was an if-chain ending
in `unknown window recipe`, so a genuinely new windowed op could only borrow an existing
recipe (and had to fake that recipe's module attributes to do it).
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import Kind, UnsupportedOpError, streamize
from streamization.registry import (REGISTRY, ConvtOut, EmitCtx, const_spec, handler_for,
                                    recipe_for, register_recipe, scoped, single_time_input,
                                    window_spec)
from helpers import trace_with_leaves


class CausalAvgPool1d(nn.Module):
    """Mean of the last k frames. Exposes only `k` -- no faked pooling attributes."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x):
        return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)


class Model(nn.Module):
    def __init__(self, k=4):
        super().__init__()
        self.conv = nn.Conv1d(2, 4, 3, padding=1)
        self.avg = CausalAvgPool1d(k)

    def forward(self, x):
        return torch.relu(self.avg(self.conv(x)))


def _register_causal_avg():
    @handler_for(CausalAvgPool1d)
    def spec(ctx):
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        k = ctx.module.k
        #                      t, k, s, d,    pl, pr, pad_value, ki, recipe_args
        return window_spec(ctx, t, k, 1, 1, k - 1, 0, 0.0, 0, {"type": "causal_avg", "k": k})

    @recipe_for(Kind.WINDOW, "causal_avg")
    def emit(ec: EmitCtx):
        # ec.x is the FIFO buffer: the k-1 frames of history are already prepended, so there
        # is deliberately no F.pad here -- that is what streaming replaces.
        return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))

    return spec, emit


def test_custom_window_op_with_its_own_recipe(streams_equal):
    """The acceptance test: a new WINDOW op declared and emitted without a library edit."""
    torch.manual_seed(0)
    model = Model().eval()
    gm = trace_with_leaves(model, CausalAvgPool1d)
    x = torch.randn(1, 2, 32)
    with scoped():
        _register_causal_avg()
        res, worst = streams_equal(model, x, hops=(1, 3, 8, 32), gm=gm)
        assert worst < 1e-5
        s = res.analysis.analysis.infos["avg"].spec
        assert (s.kind, s.k_eff, s.s, s.pl, s.pr) == (Kind.WINDOW, 4, 1, 3, 0)
        fifo = [st for st in res.state_specs if st.owner == "avg"][0]
        assert (fifo.role, fifo.init_frames) == ("fifo", 3)


def test_recipe_runs_once_per_graph_and_gets_distinct_module_names():
    """Every recipe is called twice -- forward and flush -- over one shared root dict."""
    seen = []

    class Wrapped(nn.Module):
        def __init__(self, k):
            super().__init__()
            self.k = k

        def forward(self, x):
            return F.avg_pool1d(F.pad(x, (self.k - 1, 0)), self.k, 1)

    with scoped():
        @handler_for(Wrapped)
        def spec(ctx):
            a, t = single_time_input(ctx)
            if a is None:
                return const_spec(ctx)
            k = ctx.module.k
            return window_spec(ctx, t, k, 1, 1, k - 1, 0, 0.0, 0, {"type": "wrapped", "k": k})

        @recipe_for(Kind.WINDOW, "wrapped")
        def emit(ec: EmitCtx):
            name = ec.new_module("avgwrap__stream", nn.Identity())
            seen.append(name)
            return ec.call_function(F.avg_pool1d, (ec.x, ec.recipe_args["k"], 1))

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.avg = Wrapped(3)

            def forward(self, x):
                return self.avg(x)

        gm = trace_with_leaves(M().eval(), Wrapped)
        streamize(gm, torch.randn(1, 2, 16))
    # one call for the forward graph, one for the flush graph, over one shared root dict --
    # a recipe writing a fixed name into root would silently clobber the first graph's copy
    assert len(seen) == 2, f"expected one call per graph, got {seen}"
    assert len(set(seen)) == 2, f"names collided across the two graphs: {seen}"


def test_unknown_compute_type_raises():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.k = 3

        def forward(self, x):
            return F.avg_pool1d(F.pad(x, (2, 0)), 3, 1)

    with scoped():
        @handler_for(Odd)
        def spec(ctx):
            a, t = single_time_input(ctx)
            if a is None:
                return const_spec(ctx)
            return window_spec(ctx, t, 3, 1, 1, 2, 0, 0.0, 0, {"type": "nope"})

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.odd = Odd()

            def forward(self, x):
                return self.odd(x)

        gm = trace_with_leaves(M().eval(), Odd)
        with pytest.raises(UnsupportedOpError, match="unknown window recipe nope"):
            streamize(gm, torch.randn(1, 2, 16))


def test_register_recipe_is_undone_by_scoped():
    n = len(REGISTRY.recipes)
    with scoped():
        register_recipe(Kind.WINDOW, "temp", lambda ec: None)
        assert REGISTRY.lookup_recipe(Kind.WINDOW, "temp") is not None
    assert len(REGISTRY.recipes) == n
    assert REGISTRY.lookup_recipe(Kind.WINDOW, "temp") is None


def test_builtin_recipes_are_all_registered():
    want = {(Kind.WINDOW, "conv_module"), (Kind.WINDOW, "pool_module"), (Kind.WINDOW, "conv_fn"),
            (Kind.WINDOW, "pool_fn"), (Kind.WINDOW, "pad"), (Kind.WINDOW, "unfold"),
            (Kind.CONVT, "convt_module"), (Kind.CONVT, "convt_fn"),
            (Kind.UPSAMPLE, "upsample_module"), (Kind.UPSAMPLE, "interpolate_fn"), (Kind.UPSAMPLE, "interleave")}
    assert set(REGISTRY.recipes) == want


def test_custom_convt_recipe_returns_convtout(streams_equal):
    """A CONVT recipe hands back the bias separately: it is added after the overlap-add."""
    from streamization.registry.recipes.builtin import convt_module

    calls = []

    with scoped():
        @recipe_for(Kind.CONVT, "convt_module")
        def emit(ec: EmitCtx) -> ConvtOut:
            out = convt_module(ec)
            calls.append(type(out).__name__)
            return out

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.up = nn.ConvTranspose1d(2, 3, 4, stride=2)

            def forward(self, x):
                return self.up(x)

        _, worst = streams_equal(M().eval(), torch.randn(1, 2, 16))
        assert worst < 1e-5
    assert calls and set(calls) == {"ConvtOut"}
