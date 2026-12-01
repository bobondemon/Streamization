"""Gaps in analysis / builder / handlers that mutation testing found alive (a fresh pytest per mutant, not mutmut's fork).

mutmut reported these mutants killed; a per-mutant harness showed they were not (fork mode misreports kills). Each test below
pins one behaviour that nothing else checked: a call form, a default, a number carried on a spec, or a message.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import by_name
from streamization import StreamizationError, streamize

C, T = 4, 30


class _Pre(nn.Module):
    def __init__(self, f, conv=True, mod=None):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1) if conv else nn.Identity()
        self.mod = mod
        self.f = f

    def forward(self, x):
        return self.f(self, self.conv(x))


# --- the size of a tensor that carries the dynamic time length, in every spelling -------------------------------
_SIZE_FORMS = {
    "size_dim_kw": lambda m, y: y.reshape(y.size(0), y.size(dim=1), y.size(dim=2)),
    "size_dim_pos": lambda m, y: y.reshape(y.size(0), y.size(1), y.size(2)),
    "size_tuple_indexed": lambda m, y: (lambda s: y.reshape(s[0], s[1], s[2]))(y.size()),
    "shape_tuple_indexed": lambda m, y: (lambda s: y.reshape(s[0], s[1], s[2]))(y.shape),
    "shape_attr": lambda m, y: y.reshape(y.shape[0], y.shape[1], y.shape[2]),
    "shape_arith": lambda m, y: y.reshape(y.shape[0], y.shape[1], (y.shape[2] * 2) // 2),
}


@pytest.mark.parametrize("name", list(_SIZE_FORMS))
def test_a_shape_derived_from_the_time_axis_stays_dynamic(name):
    """The chunk is shorter than the example: a baked-in length would reshape it to the wrong size."""
    f = _SIZE_FORMS[name]
    assert_streams_equal(_Pre(f), torch.randn(2, C, T))


def test_dtype_and_ndim_of_a_streamed_tensor_are_readable():
    def f(m, y):
        return y.to(y.dtype) + (y.ndim - 3) + y.to(device=y.device)
    assert_streams_equal(_Pre(f), torch.randn(2, C, T))


# --- pooling with the default stride (= kernel_size) ------------------------------------------------------------
@pytest.mark.parametrize("f", [
    lambda m, y: F.max_pool1d(y, 3),
    lambda m, y: F.avg_pool1d(y, 3),
    lambda m, y: F.max_pool1d(y, kernel_size=2),
    lambda m, y: F.avg_pool1d(y, 4),
    lambda m, y: m.mod(y),
], ids=["max_pos", "avg_pos", "max_kw", "avg_k4", "module"])
def test_pool_stride_defaults_to_the_kernel_size(f):
    assert_streams_equal(_Pre(f, mod=nn.MaxPool1d(3)), torch.randn(2, C, T))


@pytest.mark.parametrize("value", [0.0, 2.5, -1.0])
@pytest.mark.parametrize("mod", [nn.ConstantPad1d((2, 1), 0.0), nn.ConstantPad1d((0, 3), 0.0)], ids=["left_right", "right"])
def test_constant_pad_module_value_is_used(value, mod):
    """A nonzero `value` changes what the left padding holds in the FIFO: zeros would be a different signal."""
    pad = nn.ConstantPad1d(mod.padding, value)
    assert_streams_equal(_Pre(lambda m, y: m.mod(y), mod=pad), torch.randn(2, C, T))


# --- ntuple: a 1-element list for a 2-d op ----------------------------------------------------------------------
def test_a_one_element_padding_list_applies_to_every_spatial_dim():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 2, 3, 3) * 0.4)

        def forward(self, x):
            return F.conv2d(x, self.w, None, [1], [1])
    assert_streams_equal(M(), torch.randn(1, 2, 12, 6), time_dim=2)


# --- every carried state knows the example batch -----------------------------------------------------------------
@pytest.mark.parametrize("name", ["residual_lookahead", "conv_causal_tcn", "convt_basic", "convt_big_padding",
                                  "lstm_time_first_2layers", "layout_crop_head_and_tail_chain", "upsample_nearest_x2_x3",
                                  "cumulative_mean"])
def test_state_specs_record_the_example_batch(name):
    e = by_name(name)
    torch.manual_seed(0)
    model, x = e.build(), e.example_input()
    res = streamize(torch.fx.symbolic_trace(model), x, e.time_dim, batch_dim=e.batch_dim, length_step=e.length_step)
    assert res.state_specs, "the model carries no state; pick another"
    want = x.shape[e.batch_dim]
    for s in res.state_specs:
        if s.role != "h" and s.role != "c":
            assert s.example_batch == want, (s.name, s.role, s.example_batch)


# --- messages of refusals that no test read -----------------------------------------------------------------------
def test_a_reduction_over_every_dim_names_itself():
    with pytest.raises(StreamizationError, match="reduction over all dims \\(including time\\) is not streamable") as e:
        streamize(torch.fx.symbolic_trace(_Pre(lambda m, y: y.sum() + y)), torch.randn(2, C, T), -1, batch_dim=0)
    assert e.value.node


def test_a_state_over_a_batch_merged_with_another_dim_is_recorded_as_b_times_k():
    """A conv over (B*F, C, T) frames-per-row keeps a FIFO with F rows per batch item: shape ('B*5', C, 'T')."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(C, C, 3, padding=1)

        def forward(self, x):                              # (B, F, C, T)
            b, f, c, t = x.shape
            y = self.c(x.reshape(b * f, c, t))
            return y.reshape(b, f, c, t)
    x = torch.randn(2, 5, C, T)
    res = streamize(torch.fx.symbolic_trace(M().eval()), x, -1, batch_dim=0)
    fifos = [s for s in res.state_specs if s.role == "fifo"]
    assert fifos, [s.role for s in res.state_specs]
    assert [s.shape[0] for s in fifos] == ["B*5"], [s.shape for s in fifos]
