"""The StateSpec records the analysis emits, pinned field by field (a fresh-pytest-per-mutant run found them unchecked).

Outputs alone never read a state's name, role, init value or frame_numel back, so a wrong one only shows up in memory
accounting, `init_state`, and the report. Example batch is 2 throughout, so every batched shape starts with 'B'.
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import streamize

C, T, B = 4, 30, 2


class Fifo(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Head(nn.Module):
    def forward(self, x):
        return x[..., 3:] * 2


class TailHold(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3, padding=1)

    def forward(self, x):
        return self.c(x)[..., :-2]


class Convt(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.ConvTranspose1d(C, C, 4, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Sync(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv1d(C, C, 3, padding=1)
        self.b = nn.Conv1d(C, C, 5, padding=2)

    def forward(self, x):
        return self.a(F.pad(x, (2, 0)))[..., :-2] + self.b(x)


class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.MaxPool1d(3, 1, 1)

    def forward(self, x):
        return self.p(x)


class PadValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(C, C, 3)

    def forward(self, x):
        return self.c(F.pad(x, (2, 0), value=1.5))


class Gru(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.GRU(C, C, batch_first=True)

    def forward(self, x):
        return self.g(x.transpose(1, 2))[0]


class Lstm(nn.Module):
    def __init__(self):
        super().__init__()
        self.g = nn.LSTM(C, C, batch_first=True)

    def forward(self, x):
        return self.g(x.transpose(1, 2))[0]


F32, I8, BT = torch.float32, torch.int8, ("B", C, "T")
# (name, owner, role, time_dim, shape, dtype, init_frames, init_value, steady_frames, max_frames, frame_numel)
EXPECTED = {
    Fifo: [("s0_c_fifo", "c", "fifo", 2, BT, F32, 1, 0.0, 1, 2, 8)],
    Head: [("s0_getitem_drop", "getitem", "drop", 0, ("T",), I8, 3, 0.0, 0, 3, 1)],
    TailHold: [("s0_c_fifo", "c", "fifo", 2, BT, F32, 1, 0.0, 2, 2, 8),
               ("s1_getitem_hold", "getitem", "hold", 2, BT, F32, 0, 0.0, 1, 1, 8)],    # the conv's padding=1 brings one at flush
    Convt: [("s0_c_tail", "c", "tail", 2, BT, F32, 2, 0.0, 2, 2, 8),
            ("s1_c_drop", "c", "drop", 0, ("T",), I8, 1, 0.0, 0, 1, 1)],
    Sync: [("s0_pad_fifo", "pad", "fifo", 2, BT, F32, 2, 0.0, 0, 0, 8),
           ("s1_a_fifo", "a", "fifo", 2, BT, F32, 1, 0.0, 2, 2, 8),
           ("s2_getitem_hold", "getitem", "hold", 2, BT, F32, 0, 0.0, 1, 1, 8),
           ("s3_b_fifo", "b", "fifo", 2, BT, F32, 2, 0.0, 4, 4, 8),
           ("s4_add_sync_getitem", "add", "sync", 2, BT, F32, 0, 0.0, 2, 2, 8)],    # the frame the hold no longer keeps
    Pool: [("s0_p_fifo", "p", "fifo", 2, BT, F32, 1, -math.inf, 2, 2, 8)],
    PadValue: [("s0_pad_fifo", "pad", "fifo", 2, BT, F32, 2, 1.5, 0, 0, 8),
               ("s1_c_fifo", "c", "fifo", 2, BT, F32, 0, 0.0, 2, 2, 8)],
    Gru: [("s0_g_h", "g", "h", None, (1, "B", C), F32, 0, 0.0, 0, 0, 0)],
    Lstm: [("s0_g_h", "g", "h", None, (1, "B", C), F32, 0, 0.0, 0, 0, 0),
           ("s1_g_c", "g", "c", None, (1, "B", C), F32, 0, 0.0, 0, 0, 0)],
}


def _row(s):
    return (s.name, s.owner, s.role, s.time_dim, s.shape, s.dtype, s.init_frames, s.init_value,
            s.steady_frames, s.max_frames, s.frame_numel)


@pytest.mark.parametrize("cls", list(EXPECTED), ids=lambda c: c.__name__)
def test_state_specs_are_exactly_these(cls):
    res = streamize(torch.fx.symbolic_trace(cls().eval()), torch.randn(B, C, T))
    assert [_row(s) for s in res.state_specs] == EXPECTED[cls]
    assert all(s.example_batch == B for s in res.state_specs)


@pytest.mark.parametrize("cls", list(EXPECTED), ids=lambda c: c.__name__)
def test_init_state_has_the_declared_shapes_and_values(cls):
    res = streamize(torch.fx.symbolic_trace(cls().eval()), torch.randn(B, C, T))
    for spec, st in zip(res.state_specs, res.init_state(batch_size=3)):
        assert st.dtype == spec.dtype
        if spec.role in ("fifo", "tail", "hold", "sync"):
            assert st.shape[0] == 3 and st.shape[spec.time_dim] == spec.init_frames
        if spec.role == "h":
            assert st.shape[1] == 3
