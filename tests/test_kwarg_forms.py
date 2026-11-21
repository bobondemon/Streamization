"""Keyword / omitted-argument call forms of the functional handlers, found alive by the per-mutant harness.

Most tests trace with `torch.fx.symbolic_trace`, which records a call exactly as the model wrote it, so a handler that
binds names (`bind_args`, `ctx.arg(pos, "name")`) only sees a keyword or a default when the model used one.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, streamize

C, T = 4, 30
aten = torch.ops.aten


class _Net(nn.Module):
    def __init__(self, f, **mods):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        for k, v in mods.items():
            setattr(self, k, v)
        self.f = f

    def forward(self, x):
        return self.f(self, self.conv(x))


def _ok(f, x=None, **kw):
    assert_streams_equal(_Net(f, **kw), torch.randn(2, C, T) if x is None else x)


# --- aten.slice.Tensor: keyword and omitted arguments --------------------------------------------------------------------
@pytest.mark.parametrize("name,f", [
    ("positional_start", lambda m, y: aten.slice.Tensor(y, 2, 3)),
    ("positional_start_end", lambda m, y: aten.slice.Tensor(y, 2, 0, -2)),
    ("kw_dim_start", lambda m, y: aten.slice.Tensor(y, dim=2, start=3)),
    ("kw_end", lambda m, y: aten.slice.Tensor(y, 2, end=-2)),
    ("kw_dim_end", lambda m, y: aten.slice.Tensor(y, dim=2, end=-2)),
    ("other_axis_kw", lambda m, y: aten.slice.Tensor(y, dim=1, start=1, end=3, step=1)),
])
def test_aten_slice_call_forms(name, f):
    _ok(f)


def test_aten_slice_default_dim_is_the_first_axis():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(C, C))

        def forward(self, x):                       # (C, T): slice's default dim 0 is the channel axis
            return aten.slice.Tensor(self.w @ x, start=1)
    assert_streams_equal(M(), torch.randn(C, T), batch_dim=None)


# --- aten.constant_pad_nd: omitted value -----------------------------------------------------------------------------------
def test_constant_pad_nd_without_a_value_pads_with_zero():
    _ok(lambda m, y: aten.constant_pad_nd.default(y, (2, 1)))
    _ok(lambda m, y: aten.constant_pad_nd.default(y, (2, 1), 0.5))
    _ok(lambda m, y: aten.constant_pad_nd.default(y, pad=(2, 1), value=0.5))


# --- cumsum / layer_norm / batch_norm / conv_transpose: keyword forms --------------------------------------------------------
@pytest.mark.parametrize("f", [
    lambda m, y: torch.cumsum(y, dim=2),
    lambda m, y: torch.cumsum(y, 2),
    lambda m, y: torch.cumsum(y, dim=1) * 0.1,
    lambda m, y: y.cumsum(dim=2, dtype=torch.float64).float(),
], ids=["kw_dim", "positional", "other_axis", "method_dtype"])
def test_cumsum_call_forms(f):
    _ok(f)


def test_layer_norm_with_a_keyword_normalized_shape():
    _ok(lambda m, y: F.layer_norm(y.transpose(1, 2), normalized_shape=(C,)).transpose(1, 2))
    _ok(lambda m, y: F.layer_norm(y.transpose(1, 2), (C,)).transpose(1, 2))


def test_batch_norm_training_keyword_is_rejected():
    rm, rv = torch.zeros(C), torch.ones(C)
    with pytest.raises(UnsupportedOpError, match="training mode"):
        streamize(_Net(lambda m, y: F.batch_norm(y, rm, rv, training=True)), torch.randn(2, C, T))
    with pytest.raises(UnsupportedOpError, match="training mode"):
        streamize(_Net(lambda m, y: F.batch_norm(y, rm, rv, None, None, True)), torch.randn(2, C, T))
    _ok(lambda m, y: F.batch_norm(y, rm, rv, training=False))


@pytest.mark.parametrize("name,f", [
    ("defaults", lambda m, y: F.conv_transpose1d(y, m.w)),
    ("kw_stride", lambda m, y: F.conv_transpose1d(y, m.w, stride=2)),
    ("kw_bias_stride", lambda m, y: F.conv_transpose1d(y, m.w, bias=m.b, stride=2, padding=1, output_padding=1)),
    ("kw_dilation", lambda m, y: F.conv_transpose1d(y, m.w, dilation=2)),
    ("kw_padding", lambda m, y: F.conv_transpose1d(y, m.w, padding=1)),
    ("positional", lambda m, y: F.conv_transpose1d(y, m.w, m.b, 2, 1, 1, 1, 1)),
])
def test_conv_transpose_fn_call_forms(name, f):
    _ok(f, w=nn.Parameter(torch.randn(C, C, 3)), b=nn.Parameter(torch.randn(C)))


# --- max_pool / avg_pool functional forms ---------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [
    lambda m, y: F.max_pool1d(y, 3),
    lambda m, y: F.max_pool1d(y, 3, padding=1),
    lambda m, y: F.max_pool1d(y, kernel_size=3, stride=1, padding=1),
    lambda m, y: F.max_pool1d(y, 2, dilation=2, padding=1, stride=1),
    lambda m, y: F.avg_pool1d(y, 3),
    lambda m, y: F.avg_pool1d(y, 3, stride=1, padding=1),
    lambda m, y: F.avg_pool1d(y, kernel_size=2, stride=2),
], ids=["max_default_stride", "max_padding", "max_all_kw", "max_dilation", "avg_default_stride", "avg_kw", "avg_kernel_kw"])
def test_pool_fn_call_forms(f):
    _ok(f)


# --- recurrent initial state as a keyword --------------------------------------------------------------------------------------
def test_rnn_module_with_a_constant_initial_state_by_keyword_and_position():
    h0 = torch.randn(1, 2, C)
    for call in (lambda m, z: m.rnn(z, m.h0)[0], lambda m, z: m.rnn(z, hx=m.h0)[0]):
        def f(m, y, call=call):
            return call(m, y.transpose(1, 2)).transpose(1, 2)
        assert_streams_equal(_Net(f, rnn=nn.GRU(C, C, batch_first=True), h0=nn.Parameter(h0)),
                             torch.randn(2, C, T), batch_dim=None)


# --- quantize_per_channel with a keyword axis ---------------------------------------------------------------------------------
def test_per_channel_quantize_with_a_keyword_axis():
    import torch.ao.quantization.fx._decomposed  # noqa: F401
    qd = torch.ops.quantized_decomposed
    s, z = torch.full((C,), 0.02), torch.zeros(C, dtype=torch.int64)

    def f(m, y):
        y = y.float()
        q = qd.quantize_per_channel.default(y, s, z, axis=1, quant_min=-128, quant_max=127, dtype=torch.int8)
        return qd.dequantize_per_channel.default(q, s, z, axis=1, quant_min=-128, quant_max=127, dtype=torch.int8)
    _ok(f)
