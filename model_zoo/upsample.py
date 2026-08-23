"""Transposed convolutions, nearest upsampling and encoder-decoder (U-Net) models."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Seq, randn, register


@register("convt_basic", randn(1, 2, 30), tags={"convt"})
def convt_basic():
    return Seq(nn.ConvTranspose1d(2, 3, 4, stride=2, padding=1), nn.ReLU(), nn.ConvTranspose1d(3, 1, 3, stride=1, padding=1))


@register("convt_output_padding", randn(1, 2, 30), tags={"convt"})
def convt_output_padding():
    return Seq(nn.ConvTranspose1d(2, 2, 5, stride=3, padding=2, output_padding=2), nn.Tanh(), nn.ConvTranspose1d(2, 1, 4, stride=2, padding=1, output_padding=1))


@register("convt_big_padding", randn(1, 2, 30), tags={"convt"})
def convt_big_padding():
    """padding larger than k - s: frames must be held back in forward and dropped at flush."""
    return Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3), nn.ReLU(), nn.ConvTranspose1d(2, 1, 3, stride=2, padding=4, output_padding=1))


@register("convt_k_lt_s", randn(1, 2, 25), tags={"convt"})
def convt_k_lt_s():
    return Seq(nn.ConvTranspose1d(2, 2, 2, stride=3), nn.ReLU(), nn.ConvTranspose1d(2, 1, 1, stride=2, padding=0))


@register("convt_dilated_groups", randn(1, 4, 30), tags={"convt"})
def convt_dilated_groups():
    return Seq(nn.ConvTranspose1d(4, 4, 3, stride=2, padding=2, dilation=2, groups=2), nn.ReLU(), nn.ConvTranspose1d(4, 2, 3, stride=1, dilation=3, padding=1))


@register("convt_no_bias_functional", randn(1, 2, 30), tags={"convt", "functional"})
def convt_no_bias_functional():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(2, 3, 4))
            self.b = nn.Parameter(torch.randn(3))
            self.w2 = nn.Parameter(torch.randn(3, 1, 3))

        def forward(self, x):
            y = F.conv_transpose1d(x, self.w, self.b, stride=2, padding=1)
            y = torch.relu(y)
            return F.conv_transpose1d(y, self.w2, None, 1, 1)
    return M()


@register("convt2d_time_w", randn(1, 2, 6, 30), time_dim=3, tags={"convt", "2d"})
def convt2d_time_w():
    return Seq(nn.ConvTranspose2d(2, 3, (3, 4), stride=(1, 2), padding=(1, 1)), nn.ReLU(), nn.ConvTranspose2d(3, 1, (2, 3), stride=(2, 1), padding=(0, 1), output_padding=(1, 0)))


@register("convt2d_time_h", randn(1, 2, 30, 5), time_dim=2, tags={"convt", "2d"})
def convt2d_time_h():
    return Seq(nn.ConvTranspose2d(2, 2, (4, 3), stride=(2, 1), padding=(1, 1)), nn.ConvTranspose2d(2, 1, (3, 3), stride=(3, 2), padding=(2, 0)))


@register("upsample_nearest_x2_x3", randn(1, 2, 30), tags={"upsample"})
def upsample_nearest_x2_x3():
    return Seq(nn.Conv1d(2, 2, 3, padding=1), nn.Upsample(scale_factor=2), nn.Conv1d(2, 2, 3, padding=1), nn.ReLU(),
               nn.Upsample(scale_factor=3, mode="nearest-exact"), nn.Conv1d(2, 1, 5, padding=2))


@register("upsample_functional_2d", randn(1, 1, 6, 20), time_dim=3, tags={"upsample", "2d"})
def upsample_functional_2d():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(1, 2, 3, padding=1)

        def forward(self, x):
            y = F.interpolate(self.c(x), scale_factor=(1, 2), mode="nearest")
            return F.interpolate(y, scale_factor=2.0, mode="nearest")
    return M()


@register("unet_convt", randn(1, 2, 64), tags={"convt", "sync", "stride"})
def unet_convt():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = nn.Conv1d(2, 4, 3, padding=1)
            self.e2 = nn.Conv1d(4, 8, 4, stride=2, padding=1)
            self.e3 = nn.Conv1d(8, 8, 4, stride=2, padding=1)
            self.d3 = nn.ConvTranspose1d(8, 8, 4, stride=2, padding=1)
            self.d2 = nn.ConvTranspose1d(16, 4, 4, stride=2, padding=1)
            self.out = nn.Conv1d(8, 1, 3, padding=1)

        def forward(self, x):
            e1 = torch.relu(self.e1(x))
            e2 = torch.relu(self.e2(e1))
            e3 = torch.relu(self.e3(e2))
            d3 = torch.relu(self.d3(e3))
            d2 = torch.relu(self.d2(torch.cat([d3, e2], 1)))
            return self.out(torch.cat([d2, e1], 1))
    return M()


@register("autoencoder_pool_convt", randn(1, 1, 48), tags={"convt", "pool"})
def autoencoder_pool_convt():
    return Seq(nn.Conv1d(1, 4, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(4, 8, 3, padding=1), nn.ReLU(), nn.AvgPool1d(2),
               nn.ConvTranspose1d(8, 4, 2, stride=2), nn.ReLU(), nn.ConvTranspose1d(4, 1, 4, stride=2, padding=1))
