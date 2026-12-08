"""Layout ops: permute / view / unsqueeze / getitem / Linear on channels / crops."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Seq, randn, register


@register("layout_channels_last_linear", randn(2, 40, 3), time_dim=1, tags={"layout"})
def layout_channels_last_linear():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(3, 6)
            self.c = nn.Conv1d(6, 6, 3, padding=1)
            self.l2 = nn.Linear(6, 2)
            self.ln = nn.LayerNorm(6)

        def forward(self, x):                       # (B, T, C)
            y = torch.relu(self.l1(x))
            y = self.c(y.transpose(1, 2)).transpose(1, 2)
            return self.l2(self.ln(y))
    return M()


@register("layout_unsqueeze_conv2d", randn(1, 3, 40), tags={"layout", "2d"})
def layout_unsqueeze_conv2d():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(1, 2, (3, 3), padding=(1, 1))
            self.o = nn.Conv1d(6, 1, 3, padding=1)

        def forward(self, x):                       # (B, C, T)
            y = x.unsqueeze(1)                      # (B, 1, C, T)
            y = torch.relu(self.c(y))               # (B, 2, C, T)
            B, K, C, T = y.shape
            y = y.reshape(B, K * C, T)
            return self.o(y)
    return M()


@register("layout_view_with_sizes", randn(2, 4, 40), tags={"layout"})
def layout_view_with_sizes():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x):
            y = self.c(x)
            y = y.view(y.size(0), 2, 2, y.size(-1)).permute(0, 3, 1, 2)   # (B, T, 2, 2)
            y = y.flatten(2)                                               # (B, T, 4)
            return y.mT.contiguous()                                       # (B, 4, T)
    return M()


@register("layout_crop_causal_idiom", randn(1, 2, 40), tags={"layout", "crop", "causal"})
def layout_crop_causal_idiom():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=2)

        def forward(self, x):
            y = self.c(x)[:, :, :-2]          # causal via symmetric pad + crop tail
            y = torch.relu(y)
            return self.c(y)[..., 2:]          # anti-causal via crop head
    return M()


@register("layout_crop_head_and_tail_chain", randn(1, 2, 40), tags={"layout", "crop"})
def layout_crop_head_and_tail_chain():
    """The conv's crop drops one frame more than its right padding brings at flush, so one frame is held."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            y = x[..., 3:]
            y = self.c(y)[..., :-2] + x[..., 3:][..., :-2]
            return y[:, :1, 1:][..., :-2]
    return M()


@register("layout_channel_slicing", randn(1, 4, 30), tags={"layout"})
def layout_channel_slicing():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 4, 3, padding=1)

        def forward(self, x):
            a, b = x[:, :2], x[:, 2:, :]
            return self.c(a)[:, ::2] * b + self.c(b)[:, 1::2, :]
    return M()


@register("layout_dtype_and_misc_methods", randn(1, 2, 30), tags={"layout"}, dtype=None)   # forward hard-codes .float()
def layout_dtype_and_misc_methods():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            y = self.c(x.contiguous().clone().float()).to(torch.float32)
            y = y.clamp(-1, 1).abs().sqrt().neg().exp()
            return y.unsqueeze(-1).squeeze(-1).detach()
    return M()


@register("layout_time_first", randn(30, 2, 3), time_dim=0, batch_dim=1, tags={"layout"})
def layout_time_first():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(3, 3, 3, padding=1)
            self.l = nn.Linear(3, 1)

        def forward(self, x):                       # (T, B, C)
            y = x.permute(1, 2, 0)                  # (B, C, T)
            y = self.c(y)
            return self.l(y.permute(2, 0, 1))       # (T, B, 1)
    return M()


@register("layout_unflatten", randn(1, 4, 30), tags={"layout"})
def layout_unflatten():
    return Seq(nn.Conv1d(4, 4, 3, padding=1), nn.Unflatten(1, (2, 2)), nn.Flatten(1, 2), nn.Conv1d(4, 1, 1))
