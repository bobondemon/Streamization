"""Shared helpers for tests."""
import torch
import torch.fx as fx

from streamization.axis import classify_graph


def classify(module, x, time_dim=-1, **kw):
    gm = fx.symbolic_trace(module)
    return gm, classify_graph(gm, x, time_dim, **kw)


def spec_of(infos, name):
    return infos[name].spec


def trace_with_leaves(model, *leaf_types):
    """Trace `model` keeping `leaf_types` as call_module nodes.

    Plain symbolic_trace goes *through* a custom module, so a test for a registered handler
    would never see the node it registered for.
    """
    class T(fx.Tracer):
        def is_leaf_module(self, m, qualname):
            return isinstance(m, leaf_types) or super().is_leaf_module(m, qualname)

    return fx.GraphModule(model, T().trace(model))


def prepare_stream(model, x, time_dim=-1, batch_dim=0, length_step=None, dtype=torch.float64):
    """(gm, StreamizeResult, x): `model` traced, cast to `dtype` (None keeps its own) and streamized once.

    The property tests stream the same model under many generated chunkings, so the setup is done once
    here and only `verify_equivalence` is repeated. See `assert_streams_equal` for why float64.
    """
    import copy

    from streamization import streamize
    gm = fx.symbolic_trace(model.eval())
    if dtype is not None:
        gm = copy.deepcopy(gm).to(dtype)
        x = x.to(dtype) if x.is_floating_point() else x
    return gm, streamize(gm, x, time_dim, batch_dim=batch_dim, length_step=length_step), x


def tolerances(x):
    """The (rtol, atol) `assert_streams_equal` uses for an input of this dtype."""
    return (1e-9, 1e-10) if x.dtype == torch.float64 else (1e-5, 1e-6)


def long_input(x, t, frames):
    """x repeated along time to at least `frames` frames, plus a few so the flush gets a remainder."""
    reps = -(-(frames + 3) // x.shape[t])
    return torch.cat([x] * reps, dim=t)
