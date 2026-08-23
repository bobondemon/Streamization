import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import Seq


@pytest.mark.parametrize("cfg", [
    [(3, 1, 1, 1)],
    [(3, 1, 2, 1)],                      # pl > k-1 (extra left padding)
    [(5, 2, 2, 1), (3, 1, 1, 1)],
    [(4, 1, 1, 2), (3, 2, 0, 1), (2, 2, 0, 1)],
    [(1, 2, 0, 1), (2, 3, 0, 1)],        # k < s
    [(7, 3, 3, 1), (3, 1, 2, 3)],
    [(6, 4, 5, 1)],                      # pl > k - s
])
def test_conv_chains(cfg):
    torch.manual_seed(1)
    mods = []
    c = 2
    for k, s, p, d in cfg:
        mods += [nn.Conv1d(c, 3, k, stride=s, padding=p, dilation=d), nn.ReLU()]
        c = 3
    res, err = assert_streams_equal(Seq(*mods), torch.randn(2, 2, 70))
    assert err < 1e-5


def test_conv_with_bias_nonlinearity_left_padding_exact():
    """Deep-layer padding must stay zero (bias + ReLU would otherwise leak into it)."""
    torch.manual_seed(2)
    m = Seq(nn.Conv1d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 3, padding=1))
    with torch.no_grad():
        for mod in m.body:
            if isinstance(mod, nn.Conv1d):
                mod.bias.fill_(1.0)
    assert_streams_equal(m, torch.randn(1, 1, 40), hops=[1, 2, 7])


@pytest.mark.parametrize("time_dim", [2, 3])
def test_conv2d_time_axis(time_dim):
    torch.manual_seed(3)
    if time_dim == 2:
        m = Seq(nn.Conv2d(1, 3, (5, 3), stride=(2, 1), padding=(2, 1)), nn.ReLU(), nn.Conv2d(3, 1, (3, 3), padding=(0, 1)))
        x = torch.randn(1, 1, 44, 6)
    else:
        m = Seq(nn.Conv2d(1, 3, (3, 5), stride=(1, 2), padding=(1, 2)), nn.ReLU(), nn.Conv2d(3, 1, (3, 3), padding=(1, 0)))
        x = torch.randn(1, 1, 6, 44)
    assert_streams_equal(m, x, time_dim=time_dim)


def test_maxpool_uses_neg_inf_padding():
    m = Seq(nn.MaxPool1d(3, stride=2, padding=1))
    x = -torch.rand(1, 2, 31) - 3.0   # all negative: zero padding would be wrong
    assert_streams_equal(m, x)


def test_avgpool_and_pad():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.AvgPool1d(3, stride=2, padding=1)

        def forward(self, x):
            return self.p(F.pad(x, (2, 1), value=-1.0)) * 2
    assert_streams_equal(M(), torch.randn(1, 2, 33))


def test_output_tuple_and_layout():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 4, 3, padding=1)
            self.l = nn.Linear(4, 3)

        def forward(self, x):                # (B, C, T)
            y = self.c(x).transpose(1, 2)    # (B, T, C)
            B, T, C = y.shape
            y = y.reshape(B, T, C)
            return self.l(y), y.permute(2, 0, 1)
    assert_streams_equal(M(), torch.randn(2, 2, 30))


def test_hop_reported_and_steady_shapes():
    torch.manual_seed(0)
    m = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.Conv1d(2, 2, 2, stride=3))
    x = torch.randn(1, 2, 120)
    res, _ = assert_streams_equal(m, x)
    assert res.min_hop == 6
    runner = res.runner()
    sizes = []
    for i in range(0, 120, 6):
        y = runner.feed(x[..., i:i + 6])
        sizes.append((y.shape[-1], [tuple(s.shape) for s in runner.states]))
    assert len({str(s) for s in sizes[3:]}) == 1     # constant after warm-up
    assert sizes[-1][0] == 1
