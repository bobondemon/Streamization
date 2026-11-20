"""cumsum / linear_scan along time (Kind.SCAN), Tensor.unfold (Kind.WINDOW) and the statistics built on them: cumulative mean,
cumulative LayerNorm, exponential moving average, sliding-window statistics."""
import torch
import torch.nn as nn

import torch.nn.functional as F

from streamization import (CumulativeLayerNorm, CumulativeMean, ExponentialMovingAverage, SlidingWindowStat,
                           UnsupportedOpError, linear_scan)

from . import randn, register


@register("cumsum_time", randn(2, 3, 40), tags={"scan"})
def cumsum_time():
    """cumsum over time after a conv with lookahead, as a function and a method; cumsum over channels beside it."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 3, padding=1)

        def forward(self, x):
            y = self.conv(x)
            return torch.cumsum(y, dim=-1) + y.cumsum(2) * 0.5 + torch.cumsum(y, dim=1)
    return M()


@register("cumulative_mean", randn(2, 4, 48), tags={"scan"})
def cumulative_mean():
    """The DBMIF channel-attention pattern with the global average pool replaced: local(x) + conv(running mean of x)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv1d(4, 4, 5, padding=2)
            self.local = nn.Conv1d(4, 4, 1)
            self.glob = nn.Conv1d(4, 4, 1)
            self.mean = CumulativeMean()

        def forward(self, x):
            x = self.pre(x)
            return x * torch.tanh(self.local(x) + self.glob(self.mean(x)))
    return M()


@register("cumulative_mean_2d", randn(2, 3, 24, 5), time_dim=2, tags={"scan", "2d"})
def cumulative_mean_2d():
    """(B, C, T, F): the running mean over the time dim (2), per channel and frequency."""
    return nn.Sequential(nn.Conv2d(3, 3, (3, 3), padding=(1, 1)), CumulativeMean(dim=2), nn.Conv2d(3, 2, 1))


@register("cumulative_layernorm", randn(2, 6, 40), tags={"scan", "norm"})
def cumulative_layernorm():
    return nn.Sequential(nn.Conv1d(6, 6, 3, padding=1), CumulativeLayerNorm(6), nn.PReLU(), nn.Conv1d(6, 4, 1))


@register("cumulative_layernorm_no_affine", randn(1, 4, 33), tags={"scan", "norm"})
def cumulative_layernorm_no_affine():
    return nn.Sequential(CumulativeLayerNorm(4, affine=False), nn.Conv1d(4, 4, 3, dilation=2, padding=2))


@register("bad_cumprod_over_time", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported", "scan"})
def bad_cumprod_over_time():
    class M(nn.Module):
        def forward(self, x):
            return torch.cumprod(x, dim=-1)
    return M()


@register("bad_cumsum_over_folded_time", randn(2, 2, 24, 6), time_dim=2, expect_error=UnsupportedOpError, tags={"unsupported", "scan", "fold"})
def bad_cumsum_over_folded_time():
    """cumsum along dim 0 of frames folded into the batch: it would run across batch items as well."""
    class M(nn.Module):
        def forward(self, x):                                   # (B, C, T, F)
            B, C, T, F = x.shape
            y = x.permute(0, 2, 1, 3).reshape(B * T, C, F)
            return torch.cumsum(y, dim=0).reshape(B, T, C, F).permute(0, 2, 1, 3)
    return M()


@register("linear_scan_ops", randn(2, 3, 60), tags={"scan"})
def linear_scan_ops():
    """The op as the python callable and as the torch.ops packet, along time and along channels (pointwise in time)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 3, padding=1)

        def forward(self, x):
            y = self.conv(x)
            return linear_scan(y, 0.9, -1) + torch.ops.streamization.linear_scan(y, 0.5, 2) + linear_scan(y, 0.7, 1)
    return M()


@register("ema", randn(2, 4, 80), tags={"scan"})
def ema():
    """Two moving averages of the same input (fast and slow), with and without the start-up debiasing, gating a conv branch."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv1d(4, 4, 5, padding=2)
            self.fast = ExponentialMovingAverage(0.3)
            self.slow = ExponentialMovingAverage(0.02, debias=False)
            self.out = nn.Conv1d(4, 4, 1)

        def forward(self, x):
            x = self.pre(x)
            return self.out(x * torch.sigmoid(self.fast(x) - self.slow(x)))
    return M()


@register("ema_2d", randn(2, 3, 30, 5), time_dim=2, tags={"scan", "2d"})
def ema_2d():
    return nn.Sequential(nn.Conv2d(3, 3, (3, 3), padding=(1, 1)), ExponentialMovingAverage(0.2, dim=2), nn.Conv2d(3, 2, 1))


@register("sliding_stats_causal", randn(2, 3, 50), tags={"window", "stats"})
def sliding_stats_causal():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv1d(3, 3, 3, padding=1)
            self.stats = nn.ModuleList([SlidingWindowStat(s, 7) for s in ("mean", "sum", "var", "std")])

        def forward(self, x):
            x = self.pre(x)
            return torch.cat([m(x) for m in self.stats], dim=1)
    return M()


@register("sliding_stats_extrema", randn(2, 3, 50), tags={"window", "stats", "no_pt2e"})
def sliding_stats_extrema():
    """max / min pad with -inf / +inf, which a quantization observer cannot take (hence no_pt2e); centred and causal."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv1d(3, 3, 3, padding=1)
            self.stats = nn.ModuleList([SlidingWindowStat("max", 7), SlidingWindowStat("min", 7),
                                        SlidingWindowStat("max", 4, causal=False)])

        def forward(self, x):
            x = self.pre(x)
            return torch.cat([m(x) for m in self.stats], dim=1)
    return M()


@register("sliding_stats_centered", randn(2, 3, 50), tags={"window", "stats"})
def sliding_stats_centered():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.stats = nn.ModuleList([SlidingWindowStat("mean", 6, causal=False), SlidingWindowStat("std", 5, causal=False, eps=1e-6)])

        def forward(self, x):
            return torch.cat([m(x) for m in self.stats], dim=1)
    return M()


@register("sliding_stats_2d", randn(2, 3, 30, 5), time_dim=2, tags={"window", "stats", "2d"})
def sliding_stats_2d():
    return nn.Sequential(nn.Conv2d(3, 3, (3, 3), padding=(1, 1)), SlidingWindowStat("var", 5, dim=2), nn.Conv2d(3, 2, 1))


@register("unfold_time_window", randn(2, 3, 60), tags={"window"})
def unfold_time_window():
    """Tensor.unfold along time with a step > 1 (a strided window) and a reduction other than the ready-made ones."""
    class M(nn.Module):
        def forward(self, x):
            w = F.pad(x, (5, 0)).unfold(-1, 6, 2)                # (B, C, T', 6)
            return w.median(-1).values + w.prod(-1) * 0.1
    return M()


@register("unfold_other_dim", randn(2, 3, 20, 8), time_dim=2, tags={"window", "2d"})
def unfold_other_dim():
    """unfold over the frequency dim: the time axis is untouched, so the op is pointwise in time (a layout change)."""
    class M(nn.Module):
        def forward(self, x):                                    # (B, C, T, F) -> (B, C, T, F-2, 3)
            return x.unfold(3, 3, 1).sum(-1)
    return M()


@register("bad_nn_unfold", randn(1, 2, 12, 6), time_dim=2, expect_error=UnsupportedOpError, tags={"unsupported", "window"})
def bad_nn_unfold():
    """nn.Unfold is im2col (a 2d sliding block), not Tensor.unfold: still rejected."""
    return nn.Unfold((3, 3), padding=(1, 1))


@register("tuple_reductions", randn(2, 4, 40), tags={"reduce"})
def tuple_reductions():
    """max / min / median with a dim return (values, indices): frame-wise over channels, and over a sliding window."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x):
            y = self.pre(x)
            by_channel = y.max(dim=1).values - torch.min(y, 1)[0] + y.median(dim=1).values + y.max(dim=1).indices.float()
            windows = F.pad(y, (4, 0)).unfold(-1, 5, 1)                              # (B, C, T, 5)
            return by_channel.unsqueeze(1) + windows.median(-1).values
    return M()
