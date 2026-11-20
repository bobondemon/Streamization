"""Reachable `raise ctx.err(...)` branches that no test triggered (found by branch coverage of registry/handlers).

Each case must be refused by name -- a StreamizationError that carries the offending node -- with the handler's
own message, not by some earlier guard (the axis probe's length change, torch's own argument checks).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import StreamizationError, export_for_streaming, streamize

C, T = 4, 24


class _Pre(nn.Module):
    def __init__(self, f, mod=None):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.w = nn.Parameter(torch.randn(C, C, 3) * 0.3)
        self.g = nn.GRU(C, C, batch_first=True)
        self.g2 = nn.GRU(C, C)                          # seq-first
        self.hp = nn.Parameter(torch.zeros(1, 2, C))
        self.mod = mod
        self.f = f

    def forward(self, x):
        return self.f(self, self.conv(x))


_FX = {
    "maxpool_return_indices_module": (lambda m, y: m.mod(y)[0], "return_indices", nn.MaxPool1d(3, 1, 1, return_indices=True)),
    "maxpool_return_indices_fn": (lambda m, y: F.max_pool1d(y, 3, 1, 1, return_indices=True)[0], "max_pool1d_with_indices", None),
    "negative_time_pad": (lambda m, y: F.pad(y, (-1, 0)), "negative", None),
    "dynamic_pad_amount": (lambda m, y: F.pad(y, (y.shape[0], 0)), "dynamic padding", None),
    "interpolate_size": (lambda m, y: F.interpolate(y, size=2 * T), "explicit size", None),
    "upsample_size": (lambda m, y: m.mod(y), "explicit size", nn.Upsample(size=2 * T)),
    "gru_computed_h0": (lambda m, y: m.g(y.transpose(1, 2), m.hp * 2)[0],
                        "initial state", None),
    "gru_wrong_time_axis": (lambda m, y: m.g2(y.transpose(1, 2))[0], "RNN expects time axis", None),
    "tensor_index_on_batch": (lambda m, y: y[torch.tensor([0, 1])], "tensor-valued indexing", None),
    "dynamic_cumsum_dim": (lambda m, y: torch.cumsum(y, y.shape[0] - 1), "dynamic dim", None),
    "dynamic_sum_dim": (lambda m, y: y.sum(y.shape[0] - 1), "dynamic dim", None),
}


@pytest.mark.parametrize("name", list(_FX))
def test_fx_graph_is_refused_by_name(name):
    f, message, mod = _FX[name]
    model = _Pre(f, mod).eval()
    x = torch.randn(2, C, T)
    leaf = type(mod) if mod is not None else ()

    class Tracer(torch.fx.Tracer):
        def is_leaf_module(self, m, qn):
            return (leaf and m is mod) or super().is_leaf_module(m, qn)
    gm = torch.fx.GraphModule(model, Tracer().trace(model))
    with pytest.raises(StreamizationError, match=message) as e:
        streamize(gm, x, -1, batch_dim=0)
    assert e.value.node


class _Gru(nn.Module):
    def __init__(self, dropout=0.0, layers=1, h0=None, folded=False):
        super().__init__()
        self.g = nn.GRU(C, C, num_layers=layers, dropout=dropout, batch_first=True)
        self.h0, self.folded = h0, folded

    def forward(self, x):                              # x: [B, C, T]
        y = x.transpose(1, 2)
        if self.folded:
            b, t, c = y.shape
            y = y.reshape(b * t, 1, c)                 # frames folded into the batch: one sequence of length 1
        return self.g(y, self.h0) if self.h0 is not None else self.g(y)


def test_rnn_dropout_in_training_mode_is_refused_after_export():
    m = _Gru(dropout=0.5, layers=2).train()
    x = torch.randn(2, C, T)
    gm = None
    try:
        gm = export_for_streaming(m, x, -1, 0)
    except Exception:
        pytest.skip("this torch cannot export a training-mode RNN")
    with pytest.raises(StreamizationError, match="dropout") as e:
        streamize(gm, x, -1, batch_dim=0)
    assert e.value.node
