"""Thin nn.Module wrappers used by the streaming graph.

Each shares its parameters with the original module but removes the padding along the time
axis: the streaming graph keeps that history in a FIFO instead, so re-padding every chunk
would insert zeros in the middle of the sequence.

These are public (no leading underscore) because a third-party compute recipe builds on
them. A recipe must wrap rather than mutate -- `build_graphs` runs every recipe twice, once
for the forward graph and once for the flush graph, over one shared module dict.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


_CONV = {1: F.conv1d, 2: F.conv2d}
_CONVT = {1: F.conv_transpose1d, 2: F.conv_transpose2d}
_MAXPOOL = {1: F.max_pool1d, 2: F.max_pool2d}
_AVGPOOL = {1: F.avg_pool1d, 2: F.avg_pool2d}


def zero_time(v, nd: int, ki: int) -> tuple:
    v = list(v) if isinstance(v, (tuple, list)) else [v] * nd
    if len(v) == 1 and nd > 1:
        v = v * nd
    v[ki] = 0
    return tuple(v)


class StreamConv(nn.Module):
    """Conv with the time-axis padding removed (other spatial padding kept)."""

    def __init__(self, m: nn.Module, nd: int, ki: int):
        super().__init__()
        self.m = m
        self.nd, self.ki = nd, ki
        self.prepad = None
        if isinstance(m.padding, str):
            self.pad = (0,) * nd
            if m.padding == "same" and nd == 2:
                oi = 1 - ki
                total = m.dilation[oi] * (m.kernel_size[oi] - 1)
                l, r = total // 2, total - total // 2
                # F.pad order: last dim first
                self.prepad = [0, 0, 0, 0]
                pos = (nd - 1 - oi) * 2
                self.prepad[pos], self.prepad[pos + 1] = l, r
        else:
            self.pad = zero_time(m.padding, nd, ki)

    def forward(self, x):
        if self.prepad is not None:
            x = F.pad(x, self.prepad)
        m = self.m
        return _CONV[self.nd](x, m.weight, m.bias, m.stride, self.pad, m.dilation, m.groups)


class StreamPool(nn.Module):
    def __init__(self, kind: str, nd: int, ki: int, kernel, stride, padding, dilation=1,
                 count_include_pad=True, divisor_override=None):
        super().__init__()
        self.kind, self.nd = kind, nd
        self.kernel = kernel
        self.stride = kernel if stride is None else stride
        self.pad = zero_time(padding, nd, ki)
        self.dilation = dilation
        self.count_include_pad = count_include_pad
        self.divisor_override = divisor_override

    def forward(self, x):
        if self.kind == "max":
            return _MAXPOOL[self.nd](x, self.kernel, self.stride, self.pad, self.dilation, False)
        if self.nd == 1:
            return F.avg_pool1d(x, self.kernel, self.stride, self.pad, False, self.count_include_pad)
        return F.avg_pool2d(x, self.kernel, self.stride, self.pad, False, self.count_include_pad, self.divisor_override)


class StreamConvT(nn.Module):
    """Transposed conv without bias and without time padding / output_padding."""

    def __init__(self, m: nn.Module, nd: int, ki: int):
        super().__init__()
        self.m = m
        self.nd = nd
        self.pad = zero_time(m.padding, nd, ki)
        self.opad = zero_time(m.output_padding, nd, ki)

    def forward(self, x):
        m = self.m
        return _CONVT[self.nd](x, m.weight, None, m.stride, self.pad, self.opad, m.groups, m.dilation)


class FnConvT(nn.Module):
    """Functional transposed conv (weight passed in) without bias / time padding."""

    def __init__(self, nd, ki, stride, padding, output_padding, groups, dilation):
        super().__init__()
        self.nd = nd
        self.stride, self.groups, self.dilation = stride, groups, dilation
        self.pad = zero_time(padding, nd, ki)
        self.opad = zero_time(output_padding, nd, ki)

    def forward(self, x, weight):
        return _CONVT[self.nd](x, weight, None, self.stride, self.pad, self.opad, self.groups, self.dilation)


class AddBias(nn.Module):
    def __init__(self, nd: int, bias_holder: Optional[nn.Module] = None):
        super().__init__()
        self.nd = nd
        self.holder = bias_holder

    def forward(self, y, bias=None):
        b = self.holder.bias if self.holder is not None else bias
        if b is None:
            return y
        shape = [1] * y.dim()
        shape[y.dim() - self.nd - 1] = -1
        return y + b.view(shape)
