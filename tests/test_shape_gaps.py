"""Gaps in the shape handlers (getattr, getitem, folded reshape, time-merge factor) found alive by the per-mutant harness."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, streamize
from streamization.axis import classify_graph
from streamization.registry.handlers.shape import _prod, time_merge_factor

C, T = 4, 30


class _Net(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.lin = nn.Linear(C, C)
        self.f = f

    def forward(self, x):
        return self.f(self, self.conv(x))


def _infos(model, x):
    return classify_graph(torch.fx.symbolic_trace(model), x, -1, 0)


# --- tensor attributes ------------------------------------------------------------------------------------------
class _Mat(nn.Module):
    """A (C, T) matrix: .T / .mT / .H / .mH swap the two axes, twice to come back."""

    def __init__(self, f):
        super().__init__()
        self.f = f
        self.w = nn.Parameter(torch.randn(C, C))

    def forward(self, x):
        return self.f(self.w @ x)


@pytest.mark.parametrize("attr", ["T", "mT", "H", "mH"])
def test_transposing_attributes_keep_the_time_axis_trackable(attr):
    def f(y):
        z = getattr(y, attr)                       # (T, C)
        z = getattr(z, attr)                       # back to (C, T)
        return z * 2
    assert_streams_equal(_Mat(f), torch.randn(C, T), batch_dim=None)


@pytest.mark.parametrize("name,f", [
    ("dtype", lambda m, y: y.to(y.dtype) * 2),
    ("device", lambda m, y: y.to(y.device) * 2),
    ("ndim", lambda m, y: y * y.ndim),
    ("is_cuda", lambda m, y: y + y.is_cuda),
])
def test_constant_attributes_are_readable(name, f):
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


@pytest.mark.parametrize("name,f", [
    ("values", lambda m, y: y.max(dim=1).values * 2),
    ("indices", lambda m, y: y.max(dim=1).indices.to(y.dtype) + 1),
    ("min_values", lambda m, y: y.min(dim=1).values * 2),
    ("median_indices", lambda m, y: y.median(dim=1).indices.to(y.dtype) + 1),
    ("values_getitem", lambda m, y: y.max(dim=1)[0] * 2),
    ("indices_getitem", lambda m, y: y.max(dim=1)[1].to(y.dtype) + 1),
])
def test_named_fields_of_a_reduction_over_another_axis(name, f):
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


def test_the_named_fields_carry_the_time_axis():
    m = _Net(lambda m, y: y.max(dim=1).indices)
    infos = _infos(m, torch.randn(2, C, T))
    spec = [i.spec for n, i in infos.items() if n.startswith("getattr")][-1]
    assert spec.time_dim is not None and spec.out_time_dim == spec.time_dim


# --- getitem ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,f", [
    ("channel_int", lambda m, y: y[:, 1] * 2),
    ("channel_slice", lambda m, y: y[:, 1:3] * 2),
    ("newaxis_front", lambda m, y: y[None] * 2),
    ("newaxis_channel", lambda m, y: y[:, None] * 2),
    ("newaxis_back", lambda m, y: y[..., None] * 2),
    ("ellipsis_front", lambda m, y: y[..., 1:2, :] * 2),
    ("full_slices", lambda m, y: y[:, :, :] * 2),
    ("ellipsis_time_full", lambda m, y: y[..., :] * 2),
])
def test_getitem_that_leaves_the_time_axis_alone(name, f):
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


# --- the factor by which a reshape merges time with the dims inside it --------------------------------------------
@pytest.mark.parametrize("in_shape,t_in,out_shape,t_out,expect", [
    ((2, 5, 3, 7), 1, (2, 15, 7), 1, 3),              # one inner dim merged
    ((2, 5, 3, 2), 1, (2, 30), 1, 6),                 # two inner dims merged: f is their product
    ((2, 5, 1, 7), 1, (2, 5, 7), 1, None),            # f == 1 is not a merge
    ((2, 5, 3, 7), 1, (2, 16, 7), 1, None),           # the trailing dims match but the time length does not
    ((3, 5, 3, 7), 1, (2, 15, 7), 1, None),           # the leading dims differ
    ((2, 5, 3, 7), 1, (2, 15, 8), 1, None),           # the trailing dims differ
    ((2, 5, 3, 7), 1, [2, 15, 7], 1, None),           # not tuples
    ([2, 5, 3, 7], 1, (2, 15, 7), 1, None),
])
def test_time_merge_factor(in_shape, t_in, out_shape, t_out, expect):
    assert time_merge_factor(in_shape, t_in, out_shape, t_out) == expect


def test_prod_of_dims():
    assert _prod(()) == 1 and _prod((4,)) == 4 and _prod((2, 3, 5)) == 30


# --- time folded into the batch dim -------------------------------------------------------------------------------
def _fold_unfold(m, y):
    z = m.lin(y.permute(0, 2, 1).reshape(-1, C))               # fold:   (B, T, C) -> (B*T, C)
    return z.reshape(y.shape[0], -1, C).permute(0, 2, 1)       # unfold: (B*T, C) -> (B, T, C)


def test_a_fold_and_its_inverse_are_recorded_on_the_specs():
    infos = _infos(_Net(_fold_unfold), torch.randn(2, C, T))
    reshapes = [i.spec for n, i in infos.items() if n.startswith("reshape")]
    fold, unfold = reshapes
    assert fold.extra["fold"] == ("fold", 0) and fold.extra["folded"] is True
    assert unfold.extra["fold"][0] == "unfold" and unfold.extra["folded"] is False
    assert fold.extra["rewrite_time_size"] and unfold.extra["rewrite_time_size"]


def test_a_reshape_that_keeps_the_folded_dim_stays_folded():
    def f(m, y):
        z = m.lin(y.permute(0, 2, 1).reshape(-1, C))
        z = z.reshape(-1, 2, C // 2).reshape(-1, C)          # keeps dim 0 (the folded batch*time)
        return z.reshape(y.shape[0], -1, C).permute(0, 2, 1)
    infos = _infos(_Net(f), torch.randn(2, C, T))
    kept = [i.spec for n, i in infos.items() if n.startswith("reshape")][1]
    assert kept.extra["folded"] is True and "fold" not in kept.extra
    assert_streams_equal(_Net(f), torch.randn(2, C, T))


@pytest.mark.parametrize("name,f", [
    ("folded_to_other_axis", lambda m, y: m.lin(y.permute(0, 2, 1).reshape(-1, C)).reshape(C, -1)),
    ("folded_split_unevenly", lambda m, y: m.lin(y.permute(0, 2, 1).reshape(-1, C)).reshape(-1, 2, 2, C // 4 * 4 // 4)),
])
def test_a_reshape_that_breaks_the_fold_is_rejected(name, f):
    with pytest.raises(UnsupportedOpError, match="folded into the batch dim"):
        streamize(torch.fx.symbolic_trace(_Net(f)), torch.randn(2, C, T))


def test_a_reshape_that_does_not_involve_time_is_not_a_fold():
    f = lambda m, y: y.permute(0, 2, 1).reshape(y.shape[0], -1, 2, C // 2).reshape(y.shape[0], -1, C).permute(0, 2, 1)
    infos = _infos(_Net(f), torch.randn(2, C, T))
    for n, i in infos.items():
        if n.startswith("reshape"):
            assert "fold" not in i.spec.extra
    assert_streams_equal(_Net(f), torch.randn(2, C, T))
