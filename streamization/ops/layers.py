"""Running and sliding statistics over time, built from ops the tool streams exactly: `cumsum` and `linear_scan` (Kind.SCAN,
one accumulator frame) and `Tensor.unfold` (Kind.WINDOW).

They are ordinary modules of torch ops, traced through like any other; nothing here is special to the tool.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear_scan import linear_scan


class CumulativeMean(nn.Module):
    """Frame j is the mean of frames 0..j along `dim` (the time axis): a causal stand-in for a global average pool.

    `AdaptiveAvgPool1d(1)` broadcast back over time sees the whole sequence; this sees the past only, so the first
    frames are noisy statistics of a few samples. State: one accumulator frame for the sum and one for the count.
    """

    def __init__(self, dim: int = -1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x, dim=self.dim) / torch.cumsum(torch.ones_like(x), dim=self.dim)


class CumulativeLayerNorm(nn.Module):
    """cLN of Conv-TasNet on (B, C, T): frame j is normalised with the mean and variance of every value of frames 0..j
    (all channels), so it is the causal counterpart of `GroupNorm(1, C)` -- which pools over the whole sequence.

        mean_j = sum_{i<=j, c} x / (C (j+1)),   var_j = sum_{i<=j, c} x^2 / (C (j+1)) - mean_j^2

    The variance is E[x^2] - E[x]^2 (clamped at 0), which loses precision in float32 when |mean| >> std over a long
    run; normalise the input first if that matters. State: three accumulator frames (sum, sum of squares, count).
    """

    def __init__(self, num_features: int, eps: float = 1e-8, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(1, num_features, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_features, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                  # (B, C, T)
        s1 = x.sum(dim=1, keepdim=True)                                  # (B, 1, T): per-frame sum over channels
        s2 = (x * x).sum(dim=1, keepdim=True)
        n = torch.cumsum(torch.ones_like(s1), dim=-1) * float(self.num_features)
        mean = torch.cumsum(s1, dim=-1) / n
        var = torch.clamp(torch.cumsum(s2, dim=-1) / n - mean * mean, min=0.0)
        y = (x - mean) / torch.sqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight + self.bias
        return y


class ExponentialMovingAverage(nn.Module):
    """Frame j is the exponentially weighted mean of frames 0..j along `dim`: weights (1 - alpha)^(j - i) on frame i.

    `alpha` is the weight of the newest frame, as in pandas: y_j = alpha x_j + (1 - alpha) y_{j-1}. With `debias` (the default,
    pandas' `adjust=True`) the weights are normalised over the frames seen so far, so the first frames are proper weighted
    means; without it the recursion starts from zero and y_0 = alpha x_0 (pandas' `adjust=False` starts from y_0 = x_0 instead).
    One accumulator frame per scan (two with `debias`); `linear_scan` is exact and trains.
    """

    def __init__(self, alpha: float, dim: int = -1, debias: bool = True):
        super().__init__()
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha, self.dim, self.debias = alpha, dim, debias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        decay = 1.0 - self.alpha
        run = linear_scan(x, decay, self.dim)
        if self.debias:
            return run / linear_scan(torch.ones_like(x), decay, self.dim)
        return run * self.alpha


class SlidingWindowStat(nn.Module):
    """A statistic over a sliding window of `window` frames along `dim`, built on `Tensor.unfold` (a WINDOW op).

    stat: mean, sum, var, std (population, ddof = 0), max, min.
    causal=True: the window ends at the current frame. causal=False: it is centred on it (`window // 2` frames of lookahead).

    Only frames that exist count: at the start of the sequence (and at the end, when centred) the window is partial, and the
    mean / var / std divide by the number of frames in it -- unlike `F.pad` + `avg_pool1d`, which averages in the padding
    zeros. var is two-pass (sum of squared deviations from the window mean), so it does not lose precision as E[x^2] - E[x]^2 does.

    Any other statistic is a `Tensor.unfold` and a reduction away: `x.unfold(-1, w, 1).median(-1)` streams too (mind the
    padding it needs at the start).
    """

    STATS = ("mean", "sum", "var", "std", "max", "min")

    def __init__(self, stat: str, window: int, dim: int = -1, causal: bool = True, eps: float = 0.0):
        super().__init__()
        if stat not in self.STATS:
            raise ValueError(f"stat must be one of {self.STATS}")
        if window < 1:
            raise ValueError("window must be >= 1")
        self.stat, self.window, self.dim, self.causal, self.eps = stat, window, dim, causal, eps
        left = window - 1 if causal else (window - 1) // 2
        self.pad = (left, window - 1 - left)

    def _windows(self, x: torch.Tensor, value: float) -> torch.Tensor:          # (..., T) -> (..., T, window)
        return F.pad(x, self.pad, value=value).unfold(-1, self.window, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim != -1:
            x = x.movedim(self.dim, -1)
        if self.stat == "max":
            y = self._windows(x, float("-inf")).amax(-1)
        elif self.stat == "min":
            y = self._windows(x, float("inf")).amin(-1)
        else:
            win = self._windows(x, 0.0)
            if self.stat == "sum":
                y = win.sum(-1)
            else:
                mask = self._windows(torch.ones_like(x), 0.0)                    # 1 where the window holds a real frame
                n = mask.sum(-1)
                mean = win.sum(-1) / n
                if self.stat == "mean":
                    y = mean
                else:
                    dev = (win - mean.unsqueeze(-1)) * mask
                    var = (dev * dev).sum(-1) / n
                    y = var if self.stat == "var" else torch.sqrt(var + self.eps)
        return y.movedim(-1, self.dim) if self.dim != -1 else y
