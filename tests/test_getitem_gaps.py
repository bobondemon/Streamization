"""Gaps in the getitem handler that a fresh-pytest-per-mutant run found alive (see PLAN.md, P2 item 8).

Each test pins a behaviour nothing else checked: indexing other axes next to a cropped time axis, the exact boundary
of the unsupported slices, indexing a shape tuple, and reading the final state of an RNN through its (h, c) tuple.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, streamize

C, T = 4, 30


class _Net(nn.Module):
    """conv -> f: the conv gives the tensor a receptive field so a dropped index shows up in the numbers."""

    def __init__(self, f):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.f = f

    def forward(self, x):
        return self.f(self.conv(x))


def _reject(f, match):
    m = _Net(f)
    with pytest.raises(UnsupportedOpError, match=match):
        streamize(torch.fx.symbolic_trace(m), torch.randn(2, C, T))


# --- the other axes keep their index when the time axis is cropped ----------------------------------------------
@pytest.mark.parametrize("name,f", [
    ("tail_with_channel_slice", lambda y: y[:, :2, :-3]),
    ("tail_with_channel_int", lambda y: y[:, 1, :-3]),
    ("head_with_channel_slice", lambda y: y[:, :2, 3:]),
    ("head_with_channel_int", lambda y: y[:, 1, 3:]),
    ("tail_every_other_axis_indexed", lambda y: y[0:2, 1:3, :-3]),
    ("head_every_other_axis_indexed", lambda y: y[0:2, 1:3, 3:]),
    ("tail_explicit_zero_start", lambda y: y[:, :, 0:-2]),
    ("tail_ellipsis_channel", lambda y: y[:, 1:3, ..., :-2]),
])
def test_indexing_other_axes_next_to_a_cropped_time_axis(name, f):
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


# --- the exact boundaries of the unsupported slices -------------------------------------------------------------
@pytest.mark.parametrize("f,match", [
    (lambda y: y[..., :0], "fixed-length prefix"),
    (lambda y: y[..., :1], "fixed-length prefix"),
    (lambda y: y[..., 0:3], "fixed-length prefix"),
    (lambda y: y[..., 1:-1], "both start and stop"),
    (lambda y: y[..., 1:5], "both start and stop"),
    (lambda y: y[..., -3:], "suffix of the time axis"),
    (lambda y: y[..., ::2], "strided slicing"),
])
def test_unsupported_time_slices_are_rejected_as_such(f, match):
    _reject(f, match)


# --- a slice or element of a shape tuple that carries the time length stays dynamic ----------------------------
@pytest.mark.parametrize("f", [
    lambda y: y * y.shape[:2][0],
    lambda y: y * y.shape[1:][1],
    lambda y: y * y.size()[1:][1],
    lambda y: y * y.shape[-1],
])
def test_a_shape_tuple_holding_the_time_length_cannot_feed_arithmetic(f):
    _reject(f, "dynamic time length")


def test_the_batch_entry_of_a_shape_tuple_is_a_plain_constant():
    assert_streams_equal(_Net(lambda y: y * y.shape[0]), torch.randn(2, C, T))


# --- the final state of an RNN may only reach the output --------------------------------------------------------
class _Lstm(nn.Module):
    def __init__(self, use):
        super().__init__()
        self.l = nn.LSTM(C, C)
        self.use = use

    def forward(self, x):
        o, hc = self.l(x.permute(2, 0, 1))
        return self.use(o, hc)


@pytest.mark.parametrize("name,use", [
    ("unpacked_h", lambda o, hc: o + hc[0].sum()),
    ("unpacked_c", lambda o, hc: o + hc[1].sum()),
    ("both", lambda o, hc: o + (hc[0] + hc[1]).sum()),
])
def test_an_lstm_final_state_cannot_be_consumed(name, use):
    with pytest.raises(UnsupportedOpError, match="final RNN state"):
        streamize(torch.fx.symbolic_trace(_Lstm(use)), torch.randn(2, C, T))


def test_an_lstm_final_state_may_be_an_output():
    streamize(torch.fx.symbolic_trace(_Lstm(lambda o, hc: (o, hc[0]))), torch.randn(2, C, T))
