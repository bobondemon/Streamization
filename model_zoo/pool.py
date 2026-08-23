"""Pooling models."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Seq, randn, register


@register("maxpool_pad", randn(1, 2, 50), tags={"pool"})
def maxpool_pad():
    return Seq(nn.Conv1d(2, 4, 3, padding=1), nn.MaxPool1d(3, stride=2, padding=1), nn.ReLU(), nn.Conv1d(4, 2, 3, padding=1))


@register("avgpool_stride", randn(1, 2, 50), tags={"pool"})
def avgpool_stride():
    return Seq(nn.Conv1d(2, 4, 3, padding=1), nn.AvgPool1d(4, stride=2, padding=2), nn.Conv1d(4, 2, 2))


@register("conv_pool_downsample", randn(1, 2, 96), tags={"pool", "stride"})
def conv_pool_downsample():
    return Seq(nn.Conv1d(2, 4, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(4, 8, 3, padding=1), nn.ReLU(),
               nn.MaxPool1d(2), nn.Conv1d(8, 8, 3, padding=1), nn.ReLU(), nn.AvgPool1d(2), nn.Conv1d(8, 2, 1))


@register("maxpool2d_time_h", randn(1, 2, 40, 6), time_dim=2, tags={"pool", "2d"})
def maxpool2d_time_h():
    return Seq(nn.Conv2d(2, 3, 3, padding=1), nn.MaxPool2d((3, 2), stride=(2, 2), padding=(1, 0)), nn.AvgPool2d((2, 1), stride=(1, 1)))


@register("pool_functional", randn(1, 2, 50), tags={"pool", "functional"})
def pool_functional():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 4, 3, padding=1)

        def forward(self, x):
            y = F.max_pool1d(self.c(x), 3, stride=2, padding=1)
            return F.avg_pool1d(y, kernel_size=2, stride=1, padding=0) - 1.0
    return M()


@register("maxpool_dilated_negative_input", randn(1, 1, 40), tags={"pool"})
def maxpool_dilated_negative_input():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.MaxPool1d(3, stride=1, padding=1, dilation=2)

        def forward(self, x):
            return self.p(-x.abs() - 5.0)
    return M()
