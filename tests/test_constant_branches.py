"""An op applied to a value that has no time axis (a parameter, a positional table, a mask) is a constant.

Coverage showed that nearly every handler's `const_spec` early return was never executed: the zoo runs ops on
time-bearing tensors, so "the op's input is time-free" went untested. Attention builds its masks and position
encodings exactly this way (softmax / matmul / cat of constants), so each family must pass them through.
Each case computes `c = op(p)` from a [1, C, 1] parameter and multiplies the streamed conv output by it.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal

C, T = 4, 24


class _Const(nn.Module):
    def __init__(self, f, mod=None, p_shape=(1, C, 1)):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.p = nn.Parameter(torch.rand(*p_shape) + 0.5)
        self.w = nn.Parameter(torch.randn(C, C) * 0.3)
        self.mod = mod
        self.f = f

    def forward(self, x):
        return self.conv(x) * self.f(self, self.p)


def _lin_t(m, p):                                   # [1, C, 1] -> channels last -> back
    return p.transpose(1, 2)


_CASES = {
    "softmax_F": (lambda m, p: F.softmax(p, 1), None),
    "softmax_module": (lambda m, p: m.mod(p), nn.Softmax(dim=1)),
    "glu_module": (lambda m, p: m.mod(torch.cat([p, p], 1)), nn.GLU(dim=1)),
    "cumsum": (lambda m, p: torch.cumsum(p, 1), None),
    "sum_keepdim": (lambda m, p: p.sum(1, keepdim=True).expand(1, C, 1), None),
    "cat_slice": (lambda m, p: torch.cat([p, p * 2], 1)[:, :C], None),
    "stack_flatten": (lambda m, p: torch.stack([p, p], 1).reshape(1, 2 * C, 1)[:, :C], None),
    "matmul": (lambda m, p: m.w @ p, None),
    "matmul_method": (lambda m, p: p.transpose(1, 2).matmul(m.w).transpose(1, 2), None),
    "linear_fn": (lambda m, p: F.linear(p.transpose(1, 2), m.w).transpose(1, 2), None),
    "linear_module": (lambda m, p: m.mod(p.transpose(1, 2)).transpose(1, 2), nn.Linear(C, C)),
    "layer_norm_fn": (lambda m, p: F.layer_norm(p.transpose(1, 2), (C,)).transpose(1, 2), None),
    "layer_norm_module": (lambda m, p: m.mod(p.transpose(1, 2)).transpose(1, 2), nn.LayerNorm(C)),
    "batch_norm_fn": (lambda m, p: F.batch_norm(p, torch.zeros(C), torch.ones(C), training=False), None),
    "batch_norm_module": (lambda m, p: m.mod(p), nn.BatchNorm1d(C).eval()),
    "conv1d_module": (lambda m, p: m.mod(p), nn.Conv1d(C, C, 1)),
    "conv1d_fn": (lambda m, p: F.conv1d(p, m.w.unsqueeze(-1)), None),
    "avg_pool_module": (lambda m, p: m.mod(p), nn.AvgPool1d(1)),
    "max_pool_fn": (lambda m, p: F.max_pool1d(p, 1), None),
    "pad_fn": (lambda m, p: F.pad(p, (1, 1))[:, :, 1:2], None),
    "relu_chain": (lambda m, p: torch.relu(p - 1.0) + 1.0, None),
    "getitem_slice": (lambda m, p: p[:, :C], None),
    "transpose_view": (lambda m, p: p.transpose(1, 2).reshape(1, C, 1), None),
    "gru_module": (lambda m, p: m.mod(p.transpose(1, 2))[0].mean(1).unsqueeze(-1), nn.GRU(C, C, batch_first=True)),
    "upsample_module": (lambda m, p: m.mod(p)[:, :, :1], nn.Upsample(scale_factor=2)),
    "convt_module": (lambda m, p: m.mod(p)[:, :, :1], nn.ConvTranspose1d(C, C, 2)),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_op_on_a_constant_passes_through(name):
    f, mod = _CASES[name]
    torch.manual_seed(0)
    model = _Const(f, mod)
    gm = None
    if name.startswith(("softmax_module", "glu", "linear_module", "layer_norm_module", "batch_norm_module",
                        "conv1d_module", "avg_pool_module", "gru", "upsample", "convt")):
        # a module must stay a leaf for its own handler to run (fx would otherwise trace through it)
        class Tracer(torch.fx.Tracer):
            def is_leaf_module(self, m, qn):
                return m is model.mod or super().is_leaf_module(m, qn)
        gm = torch.fx.GraphModule(model, Tracer().trace(model))
    assert_streams_equal(model.eval(), torch.randn(2, C, T), gm=gm)
