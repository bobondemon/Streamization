"""Receptive-field rules and alignment errors that the per-mutant harness found unchecked.

`test_analysis_empirical` measures the reach of the zoo models and of generated ones; none of them stacks a stride with a
crop, a left pad, or an upsample, so the offset terms (`crop * S`, `pl * S`, `p - k_eff + 1`, `(f - 1) / f`) were never
pinned. Each value below was derived by hand (the comment) and, where the rates are integers, measured too.
"""
from __future__ import annotations

from fractions import Fraction as Fr

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers import prepare_stream
from test_analysis_empirical import check_reach

C, T = 4, 40


class StrideCrop(nn.Module):             # conv j reads 2j-1..2j+1; the crop of 2 shifts it by 2 frames of that stream
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)[..., 2:]


class PadStride(nn.Module):              # left pad 3, then conv j reads padded 2j..2j+2 = input 2j-3..2j-1
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, stride=2)

    def forward(self, x):
        return self.c(F.pad(x, (3, 0)))


class StrideTail(nn.Module):             # dropping the tail does not move the reach
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)[..., :-2]


class Conv5Stride3(nn.Module):           # j reads 3j-2..3j+2
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 5, stride=3, padding=2)

    def forward(self, x):
        return self.c(x)


class Up2(nn.Module):                    # nearest x2 after a k=3 conv: fractional rate, so [a, b] is a superset
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, padding=1)

    def forward(self, x):
        return F.interpolate(self.c(x), scale_factor=2)


class Up3Crop(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, padding=1)

    def forward(self, x):
        return F.interpolate(self.c(x), scale_factor=3)[..., 2:]


class Gru(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.GRU(C, C, batch_first=True)

    def forward(self, x):
        return self.g(x.transpose(1, 2))[0].transpose(1, 2)


def _out(model):
    gm, res, x = prepare_stream(model, torch.randn(2, C, T))
    return gm, res, x, res.analysis.analysis.output_infos[0]


@pytest.mark.parametrize("cls,S,a,b", [
    (StrideCrop, 2, 3, 5),
    (PadStride, 2, -3, -1),
    (StrideTail, 2, -1, 1),
    (Conv5Stride3, 3, -2, 2),
])
def test_integer_rate_reach_is_exact_and_measured(cls, S, a, b):
    gm, res, x, o = _out(cls())
    assert (o.S, o.a, o.b) == (S, a, b)
    assert check_reach(gm, res, x) == 1


@pytest.mark.parametrize("cls,S,a,b", [
    (Up2, Fr(1, 2), Fr(-3, 2), 1),
    (Up3Crop, Fr(1, 3), -1, Fr(5, 3)),
])
def test_upsample_reach_is_the_claimed_superset(cls, S, a, b):
    gm, res, x, o = _out(cls())
    assert (o.S, o.a, o.b) == (S, a, b)
    assert check_reach(gm, res, x) == 1            # measured reach lies inside the claim


def test_an_rnn_reaches_back_forever_and_not_forward():
    _, _, _, o = _out(Gru())
    assert (o.S, o.a, o.b) == (1, -float("inf"), 0)
