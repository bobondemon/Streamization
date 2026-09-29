"""`*_like` factories on a time-bearing tensor, GroupNorm / InstanceNorm on frames folded into the batch, weight_norm."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import UnsupportedOpError

from . import Seq, randn, register

wn = nn.utils.parametrizations.weight_norm


@register("like_factories", randn(2, 3, 40), tags={"pointwise", "factory"})
def like_factories():
    """zeros_like / ones_like / full_like of a time-bearing tensor are pointwise (e.g. a fixed-point iteration's z0)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 3, padding=1)
            self.gate = nn.Conv1d(3, 3, 5, padding=2)

        def forward(self, x):
            z = torch.zeros_like(x)
            for _ in range(2):
                z = torch.tanh(self.conv(z + x)) * torch.ones_like(x) + torch.full_like(x, 0.5) * self.gate(x)
            return z
    return M()


class _Framewise(nn.Module):
    """(B, C, T, F): fold time into the batch, normalise every frame on its own, unfold."""

    def __init__(self, norm, c=4):
        super().__init__()
        self.inp = nn.Conv2d(2, c, (3, 3), padding=(1, 1))
        self.norm = norm
        self.out = nn.Conv2d(c, 2, 1)

    def forward(self, x):
        y = self.inp(x).permute(0, 2, 1, 3)                     # (B, T, C, F)
        B, T, C, Fq = y.shape
        y = self.norm(y.reshape(B * T, C, Fq))                  # (B*T, C, F): one sample per frame
        return self.out(y.reshape(B, T, C, Fq).permute(0, 2, 1, 3))


@register("groupnorm_framewise", randn(2, 2, 24, 12), time_dim=2, tags={"norm", "2d", "fold"})
def groupnorm_framewise():
    return _Framewise(nn.GroupNorm(2, 4))


@register("instancenorm_framewise", randn(2, 2, 24, 12), time_dim=2, tags={"norm", "2d", "fold"})
def instancenorm_framewise():
    return _Framewise(nn.InstanceNorm1d(4))


@register("functional_norms_framewise", randn(2, 2, 24, 12), time_dim=2, tags={"norm", "2d", "fold"})
def functional_norms_framewise():
    class N(nn.Module):
        def forward(self, y):
            return F.instance_norm(F.group_norm(y, 2), use_input_stats=True)
    return _Framewise(N())


@register("groupnorm_time_major", randn(24, 4, 12), time_dim=0, batch_dim=None, tags={"norm", "fold"})
def groupnorm_time_major():
    """(T, C, F) with time as dim 0: every frame is one sample of the norm."""
    return Seq(nn.GroupNorm(2, 4), nn.ReLU(), nn.GroupNorm(4, 4))


@register("weight_norm_convs", randn(1, 2, 48), tags={"conv", "parametrization"})
def weight_norm_convs():
    """torch.nn.utils.parametrizations.weight_norm on Conv1d / ConvTranspose1d streams as it is (no remove_parametrizations)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = wn(nn.Conv1d(2, 4, 4, stride=2, padding=1))
            self.d = wn(nn.ConvTranspose1d(4, 2, 4, stride=2, padding=1))
            self.e = wn(nn.Conv1d(2, 2, 3, dilation=2, padding="same"))

        def forward(self, x):
            return self.e(torch.relu(self.d(torch.relu(self.c(x)))))
    return M()


@register("bad_instancenorm_over_time", randn(1, 4, 20), expect_error=UnsupportedOpError, tags={"unsupported", "norm"})
def bad_instancenorm_over_time():
    return Seq(nn.Conv1d(4, 4, 3, padding=1), nn.InstanceNorm1d(4))


@register("bad_functional_group_norm_over_time", randn(1, 4, 20), expect_error=UnsupportedOpError, tags={"unsupported", "norm"})
def bad_functional_group_norm_over_time():
    class M(nn.Module):
        def forward(self, x):
            return F.group_norm(x, 2)
    return M()
