"""Convolutional models (1d / 2d, causal / non-causal, strided, dilated, functional)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Seq, randn, register


class CausalBlock(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.pad = nn.ConstantPad1d(((k - 1) * d, 0), 0.0)
        self.conv = nn.Conv1d(c, c, k, dilation=d)

    def forward(self, x):
        return torch.relu(self.conv(self.pad(x))) + x


@register("conv_causal_tcn", randn(2, 4, 64), tags={"conv", "causal"})
def conv_causal_tcn():
    return nn.Sequential(nn.Conv1d(4, 4, 1), CausalBlock(4, 3, 1), CausalBlock(4, 3, 2), CausalBlock(4, 3, 4), nn.Conv1d(4, 2, 1))


@register("conv_noncausal_stack", randn(2, 3, 50), tags={"conv"})
def conv_noncausal_stack():
    return Seq(nn.Conv1d(3, 8, 5, padding=2), nn.BatchNorm1d(8), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1), nn.GELU(),
               nn.Conv1d(8, 2, 7, padding=3))


@register("conv_strided_dilated", randn(1, 2, 90), tags={"conv", "stride"})
def conv_strided_dilated():
    return Seq(nn.Conv1d(2, 4, 5, stride=2, padding=2), nn.ReLU(), nn.Conv1d(4, 4, 3, stride=3, padding=2, dilation=2),
               nn.Tanh(), nn.Conv1d(4, 2, 4, stride=1, padding=0, dilation=3))


@register("conv_k_lt_s", randn(1, 2, 70), tags={"conv", "stride"})
def conv_k_lt_s():
    return Seq(nn.Conv1d(2, 3, 1, stride=2), nn.ReLU(), nn.Conv1d(3, 2, 2, stride=3), nn.Conv1d(2, 2, 3, stride=5, padding=1))


@register("conv_asymmetric_pad", randn(1, 2, 60), tags={"conv"})
def conv_asymmetric_pad():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(2, 4, 4)
            self.c2 = nn.Conv1d(4, 2, 3)

        def forward(self, x):
            y = F.pad(x, (3, 0))
            y = torch.relu(self.c1(y))
            y = F.pad(y, (0, 2), value=0.5)
            return self.c2(y)
    return M()


@register("conv_same_padding", randn(1, 2, 40), tags={"conv"})
def conv_same_padding():
    return Seq(nn.Conv1d(2, 4, 4, padding="same"), nn.SiLU(), nn.Conv1d(4, 2, 5, padding="same", dilation=2))


@register("conv2d_time_h", randn(2, 1, 40, 8), time_dim=2, tags={"conv", "2d"})
def conv2d_time_h():
    return Seq(nn.Conv2d(1, 4, (3, 3), stride=(1, 2), padding=(1, 1)), nn.ReLU(), nn.Conv2d(4, 4, (5, 2), stride=(2, 1), padding=(2, 0)),
               nn.Conv2d(4, 2, (2, 1), padding=(0, 0)))


@register("conv2d_time_w", randn(2, 1, 8, 40), time_dim=3, tags={"conv", "2d"})
def conv2d_time_w():
    return Seq(nn.Conv2d(1, 4, (3, 3), stride=(2, 1), padding=(1, 1)), nn.ReLU(), nn.Conv2d(4, 2, (2, 5), stride=(1, 2), padding=(0, 2)))


@register("conv2d_same_other_dim", randn(1, 1, 12, 30), time_dim=3, tags={"conv", "2d"})
def conv2d_same_other_dim():
    return Seq(nn.Conv2d(1, 3, (4, 3), padding="same"), nn.ReLU(), nn.Conv2d(3, 1, (3, 4), padding="same"))


@register("conv_functional", randn(1, 2, 50), tags={"conv", "functional"})
def conv_functional():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(4, 2, 5))
            self.b1 = nn.Parameter(torch.randn(4))
            self.w2 = nn.Parameter(torch.randn(2, 4, 3))

        def forward(self, x):
            y = F.conv1d(x, self.w1, self.b1, stride=2, padding=2)
            y = torch.relu(y)
            return F.conv1d(y, self.w2, None, 1, 1, 1, 1)
    return M()


@register("conv_unbatched", randn(2, 45), tags={"conv", "unbatched"}, batch_dim=None)
def conv_unbatched():
    return Seq(nn.Conv1d(2, 4, 3, padding=1), nn.ReLU(), nn.Conv1d(4, 1, 4, stride=2, padding=1))


@register("conv_groups_depthwise", randn(1, 4, 40), tags={"conv"})
def conv_groups_depthwise():
    return Seq(nn.Conv1d(4, 4, 5, padding=2, groups=4), nn.Conv1d(4, 8, 1), nn.ReLU(), nn.Conv1d(8, 8, 3, padding=1, groups=2))
