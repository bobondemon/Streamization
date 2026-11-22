"""Gaps in `emit_copy` (in-place methods, reshape that folds / unfolds time) found alive by the per-mutant harness.

In-place methods write into a private clone so a buffered state is never mutated through an alias; a reshape that
unfolds time from the batch dim needs the batch size.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, streamize

C, T = 4, 30


class _Net(nn.Module):
    def __init__(self, f, conv=True):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.lin = nn.Linear(C, C)
        self.f = f
        self.use_conv = conv

    def forward(self, x):
        return self.f(self, self.conv(x))


@pytest.mark.parametrize("name,f", [
    ("add_", lambda m, y: (lambda z: z.add_(1.5))(y * 2)),
    ("mul_", lambda m, y: (lambda z: z.mul_(3.0))(y + 1)),
    ("relu_", lambda m, y: (lambda z: z.relu_())(y * 2)),
    ("clamp_kw", lambda m, y: (lambda z: z.clamp_(min=0.1, max=0.5))(y * 2)),
    ("neg_no_args", lambda m, y: (lambda z: z.neg_())(y * 2)),
    ("sub_alpha_kw", lambda m, y: (lambda z: z.sub_(y, alpha=3))(y * 2)),
])
def test_in_place_methods_stream_like_offline(name, f):
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


def test_an_in_place_op_does_not_corrupt_the_buffered_input_of_a_conv():
    """`x` is both read by a conv (which buffers it) and then mutated: the stream must still see the old values."""
    def f(m, y):
        z = y * 2
        c = nn.functional.conv1d(z, m.conv.weight, padding=1)
        return c + z.mul_(5.0)
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


def _fold_unfold(batch):
    def f(m, y):
        z = m.lin(y.permute(0, 2, 1).reshape(-1, C))        # (B*T, C)
        return z.reshape(batch, y.shape[2], C).permute(0, 2, 1)
    return f


def test_unfolding_time_with_an_explicit_batch_size_of_one():
    assert_streams_equal(_Net(_fold_unfold(1)), torch.randn(1, C, T))


@pytest.mark.parametrize("batch", [1, 3])
def test_folding_time_into_batch_and_back_for_a_dynamic_batch(batch):
    def f(m, y):
        z = m.lin(y.permute(0, 2, 1).reshape(-1, C))
        return z.reshape(y.shape[0], -1, C).permute(0, 2, 1)
    assert_streams_equal(_Net(f), torch.randn(batch, C, T))


def test_unfolding_time_from_the_batch_needs_an_explicit_batch_size():
    def f(m, y):
        z = m.lin(y.permute(0, 2, 1).reshape(-1, C))
        return z.reshape(-1, y.shape[2], C)                 # batch = -1: ambiguous in an empty chunk
    with pytest.raises(UnsupportedOpError, match=r"node 'reshape[^']*'.*explicit batch size"):
        streamize(torch.fx.symbolic_trace(_Net(f)), torch.randn(2, C, T))
