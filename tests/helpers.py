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
