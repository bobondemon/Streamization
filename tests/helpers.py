"""Shared helpers for tests."""
import torch
import torch.fx as fx

from streamization.axis import classify_graph


def classify(module, x, time_dim=-1, **kw):
    gm = fx.symbolic_trace(module)
    return gm, classify_graph(gm, x, time_dim, **kw)


def spec_of(infos, name):
    return infos[name].spec
