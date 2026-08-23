import itertools

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from model_zoo import Seq

GRID = [(k, s, p, op, d) for k, s, p, op, d in itertools.product([1, 2, 3, 4, 5], [1, 2, 3], [0, 1, 3], [0, 1, 2], [1, 2])
        if op < s and op < d * (k - 1) + 1 or op == 0]


@pytest.mark.parametrize("k,s,p,op,d", GRID)
def test_convt_grid(k, s, p, op, d):
    torch.manual_seed(0)
    m = Seq(nn.ConvTranspose1d(2, 3, k, stride=s, padding=p, output_padding=op, dilation=d))
    x = torch.randn(1, 2, 23)
    try:
        m(x)
    except RuntimeError:
        pytest.skip("invalid offline configuration")
    assert_streams_equal(m, x, hops=[1, 2, 5, 23])


def test_convt_groups_and_bias_exact():
    torch.manual_seed(0)
    m = Seq(nn.ConvTranspose1d(4, 4, 5, stride=2, padding=2, groups=2), nn.ReLU(), nn.ConvTranspose1d(4, 2, 3, stride=3, padding=1, output_padding=2))
    with torch.no_grad():
        for mod in m.body:
            if isinstance(mod, nn.ConvTranspose1d):
                mod.bias.fill_(3.0)
    assert_streams_equal(m, torch.randn(1, 4, 30))


def test_convt_state_sizes_reported():
    torch.manual_seed(0)
    m = Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3))   # tau = 2, D = 3, h = 1
    res, _ = assert_streams_equal(m, torch.randn(1, 2, 30))
    roles = {s.role: s for s in res.state_specs}
    assert roles["tail"].steady_frames == 2 and roles["drop"].init_frames == 3 and roles["hold"].steady_frames == 1
