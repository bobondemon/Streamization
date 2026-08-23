"""Multi-branch models: residual adds with different lookahead, concatenation, broadcasting constants."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import Seq, randn, register


class ResBlock(nn.Module):
    def __init__(self, c, k, causal=False):
        super().__init__()
        self.causal = causal
        self.pad = (k - 1, 0) if causal else (k // 2, (k - 1) - k // 2)
        self.conv = nn.Conv1d(c, c, k)
        self.bn = nn.BatchNorm1d(c)

    def forward(self, x):
        return x + torch.relu(self.bn(self.conv(F.pad(x, self.pad))))


@register("residual_lookahead", randn(2, 4, 48), tags={"sync"})
def residual_lookahead():
    return Seq(nn.Conv1d(4, 4, 1), ResBlock(4, 5), ResBlock(4, 3), nn.Conv1d(4, 2, 1))


@register("residual_causal_and_noncausal", randn(1, 4, 48), tags={"sync", "causal"})
def residual_causal_and_noncausal():
    return Seq(ResBlock(4, 3, causal=True), ResBlock(4, 4), ResBlock(4, 7, causal=True), nn.Conv1d(4, 1, 1))


@register("residual_three_way", randn(1, 3, 40), tags={"sync"})
def residual_three_way():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(3, 3, 3, padding=1)
            self.b = nn.Conv1d(3, 3, 5, padding=2)
            self.c = nn.Conv1d(3, 3, 7, padding=3)

        def forward(self, x):
            return x + self.a(x) + self.b(x) * self.c(x)
    return M()


@register("dense_concat", randn(1, 2, 40), tags={"sync", "cat"})
def dense_concat():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3, padding=1)
            self.b = nn.Conv1d(4, 2, 5, padding=2)
            self.c = nn.Conv1d(6, 1, 3, padding=1)

        def forward(self, x):
            y1 = torch.cat([x, torch.relu(self.a(x))], dim=1)
            y2 = torch.cat([y1, torch.relu(self.b(y1))], 1)
            return self.c(y2)
    return M()


@register("broadcast_constant_mul", randn(2, 3, 40), tags={"sync", "const"})
def broadcast_constant_mul():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.rand(1, 3, 1))
            self.shift = nn.Parameter(torch.rand(3, 1))
            self.c = nn.Conv1d(3, 3, 3, padding=1)

        def forward(self, x):
            return self.c(x * self.scale + self.shift) * 0.5 + x
    return M()


@register("residual_strided_branches", randn(1, 4, 64), tags={"sync", "stride"})
def residual_strided_branches():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(4, 4, 3, stride=2, padding=1)
            self.p = nn.AvgPool1d(3, stride=2, padding=1)
            self.d = nn.Conv1d(4, 4, 5, stride=2, padding=2)

        def forward(self, x):
            return torch.sigmoid(self.c(x)) * self.p(x) + self.d(x)
    return M()


@register("same_tensor_twice", randn(1, 2, 30), tags={"sync"})
def same_tensor_twice():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            y = self.c(x)
            return y * y + torch.maximum(y, x) - torch.where(x > 0, x, y)
    return M()


@register("stack_branches", randn(1, 2, 30), tags={"sync", "cat"})
def stack_branches():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3, padding=1)
            self.b = nn.Conv1d(2, 2, 5, padding=2)

        def forward(self, x):
            s = torch.stack([self.a(x), self.b(x), x], dim=1)   # (B, 3, C, T)
            return s.sum(dim=1).amax(dim=1, keepdim=True)
    return M()


@register("unet_skip_1d", randn(1, 2, 64), tags={"sync", "stride"})
def unet_skip_1d():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = nn.Conv1d(2, 4, 3, padding=1)
            self.e2 = nn.Conv1d(4, 8, 4, stride=2, padding=1)
            self.m = nn.Conv1d(8, 8, 3, padding=1)
            self.up = nn.Upsample(scale_factor=2)
            self.d1 = nn.Conv1d(12, 4, 3, padding=1)
            self.out = nn.Conv1d(4, 1, 1)

        def forward(self, x):
            e1 = torch.relu(self.e1(x))
            e2 = torch.relu(self.e2(e1))
            m = torch.relu(self.m(e2))
            d = torch.cat([self.up(m), e1], dim=1)
            return self.out(torch.relu(self.d1(d)))
    return M()
