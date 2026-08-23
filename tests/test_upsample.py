import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import UnsupportedOpError
from conftest import assert_streams_equal
from model_zoo import Seq


@pytest.mark.parametrize("f", [2, 3, 4])
@pytest.mark.parametrize("mode", ["nearest", "nearest-exact"])
def test_upsample_nearest(f, mode):
    torch.manual_seed(0)
    m = Seq(nn.Conv1d(2, 2, 3, padding=1), nn.Upsample(scale_factor=f, mode=mode), nn.Conv1d(2, 1, 4, padding=2))
    assert_streams_equal(m, torch.randn(1, 2, 30), hops=[1, 3, 30])


def test_linear_interpolation_is_unsupported():
    with pytest.raises(UnsupportedOpError, match="linear"):
        assert_streams_equal(Seq(nn.Upsample(scale_factor=2, mode="linear")), torch.randn(1, 2, 30))


def test_fractional_rates_min_hop():
    torch.manual_seed(0)
    m = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.Upsample(scale_factor=3), nn.Conv1d(2, 2, 2, stride=2))
    res, _ = assert_streams_equal(m, torch.randn(1, 2, 60))
    assert res.min_hop == 4
