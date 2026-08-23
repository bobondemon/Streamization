import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import Seq


def test_residual_different_lookahead_hop1():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 5, padding=2)

        def forward(self, x):
            return self.c(x) + x
    res, err = assert_streams_equal(M(), torch.randn(1, 2, 30), hops=[1, 2, 30])
    sync = [s for s in res.state_specs if s.role == "sync"]
    assert len(sync) == 1 and sync[0].steady_frames == 2      # identity branch is 2 frames ahead


def test_sync_elided_when_aligned():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3, padding=1)
            self.b = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            return self.a(x) + self.b(x)
    res, _ = assert_streams_equal(M(), torch.randn(1, 2, 30))
    assert not [s for s in res.state_specs if s.role == "sync"]


def test_three_way_and_cat():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3, padding=1)
            self.b = nn.Conv1d(2, 2, 7, padding=3)
            self.c = nn.Conv1d(6, 1, 1)

        def forward(self, x):
            return self.c(torch.cat([x, self.a(x), self.b(x)], dim=1)) + x.sum(1, keepdim=True)
    assert_streams_equal(M(), torch.randn(1, 2, 40))


def test_crop_head_tail_and_pad_mix():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 4)

        def forward(self, x):
            y = F.pad(x, (5, 1))
            y = self.c(y)[..., 1:][..., :-2]
            return y + x
    assert_streams_equal(M(), torch.randn(1, 2, 40), hops=[1, 3, 40])


def test_sync_inputs_with_different_ranks():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 1, 3, padding=1)

        def forward(self, x):                  # (B, C, T)
            y = self.c(x).squeeze(1)           # (B, T)
            return x * y.unsqueeze(1) + y[0]   # (B, C, T) * (B, 1, T) + (T,)
    assert_streams_equal(M(), torch.randn(1, 2, 30))
