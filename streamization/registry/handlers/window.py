"""Window ops: conv, pool and pad -- the Kind.WINDOW family."""
from __future__ import annotations

import torch.nn as nn
from torch.fx import Node

import torch
import torch.nn.functional as F

from ...temporal import NEG_INF, Kind, TemporalSpec
from .context import NodeCtx
from .helpers import batch_axis_spec, bind_args, const_spec, layout_spec, norm_dim, ntuple, single_time_input, spatial_index, tensor_rank


def window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, recipe_args) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec


def _conv_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        m = ctx.module
        rank = tensor_rank(ctx.in_shape(a))
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        if m.padding_mode != "zeros":
            raise ctx.err(f"padding_mode='{m.padding_mode}' not supported (only zeros)")
        k = m.kernel_size[ki]
        s = m.stride[ki]
        d = m.dilation[ki]
        if isinstance(m.padding, str):
            if m.padding == "valid":
                pl = pr = 0
            else:  # same
                if s != 1:
                    raise ctx.err("padding='same' with stride != 1")
                total = d * (k - 1)
                pl, pr = total // 2, total - total // 2
        else:
            pl = pr = m.padding[ki]
        return window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki,
                            {"type": "conv_module", "nd": nd, "target": ctx.node.target})
    return h


_CONV_FN_NAMES = ["input", "weight", "bias", "stride", "padding", "dilation", "groups"]


def _conv_fn(nd: int, fn=None):
    """`fn`, when given, is the Python-API conv the recipe emits instead of the node's own target.

    The ATen pack passes F.conv1d / F.conv2d: an ATen conv takes list-valued stride / padding
    and has a separate `.padding` overload for the string forms, while F.conv* accepts both.
    """
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        b = bind_args(ctx, _CONV_FN_NAMES, {"bias": None, "stride": 1, "padding": 0, "dilation": 1, "groups": 1})
        if b["input"] is not a:
            raise ctx.err("time axis must be on the conv input, not the weight")
        rank = tensor_rank(ctx.in_shape(a))
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        wshape = ctx.in_shape(b["weight"])
        if wshape is None:
            raise ctx.err("conv weight must be a graph node (get_attr)")
        k = wshape[2 + ki]
        s = ntuple(b["stride"], nd)[ki]
        d = ntuple(b["dilation"], nd)[ki]
        pad = b["padding"]
        recipe_args = {"type": "conv_fn", "nd": nd, "bound": b}
        if fn is not None:
            recipe_args["fn"] = fn
        if isinstance(pad, str):
            if pad == "valid":
                pl = pr = 0
            else:
                if s != 1:
                    raise ctx.err("padding='same' with stride != 1")
                total = d * (k - 1)
                pl, pr = total // 2, total - total // 2
                if nd == 2:             # 'same' along the other spatial dim, as an explicit F.pad
                    oi = 1 - ki
                    total_o = ntuple(b["dilation"], nd)[oi] * (wshape[2 + oi] - 1)
                    prepad = [0, 0, 0, 0]
                    pos = (nd - 1 - oi) * 2
                    prepad[pos], prepad[pos + 1] = total_o // 2, total_o - total_o // 2
                    recipe_args["prepad"] = prepad
        else:
            pl = pr = ntuple(pad, nd)[ki]
        return window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki, recipe_args)
    return h


def _pool_params(ctx, kind, nd, ki, kernel, stride, padding, dilation, ceil_mode, count_include_pad):
    if isinstance(stride, (tuple, list)) and len(stride) == 0:
        stride = None                   # ATen's "same as kernel_size"
    k = ntuple(kernel, nd)[ki]
    s = ntuple(kernel if stride is None else stride, nd)[ki]
    p = ntuple(padding, nd)[ki]
    d = ntuple(dilation, nd)[ki]
    if ceil_mode:
        raise ctx.err("ceil_mode=True pooling is not supported in v1")
    if kind == "avg" and not count_include_pad and p > 0:
        raise ctx.err("AvgPool with count_include_pad=False and time padding > 0 is not supported in v1")
    return k, s, p, d


def _pool_module(kind: str, nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        m = ctx.module
        if getattr(m, "return_indices", False):
            raise ctx.err("return_indices=True not supported")
        rank = tensor_rank(ctx.in_shape(a))
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        dil = getattr(m, "dilation", 1)
        cip = getattr(m, "count_include_pad", True)
        k, s, p, d = _pool_params(ctx, kind, nd, ki, m.kernel_size, m.stride, m.padding, dil, m.ceil_mode, cip)
        pv = NEG_INF if kind == "max" else 0.0
        return window_spec(ctx, t, k, s, d, p, p, pv, ki,
                            {"type": "pool_module", "kind": kind, "nd": nd, "target": ctx.node.target})
    return h


_MAXPOOL_FN = ["input", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
_AVGPOOL_FN = ["input", "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"]


def _pool_fn(kind: str, nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        rank = tensor_rank(ctx.in_shape(a))
        if kind == "max" and bind_args(ctx, _MAXPOOL_FN, {"return_indices": False})["return_indices"]:
            raise ctx.err("return_indices=True not supported")
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        if kind == "max":
            b = bind_args(ctx, _MAXPOOL_FN, {"stride": None, "padding": 0, "dilation": 1, "ceil_mode": False, "return_indices": False})
            k, s, p, d = _pool_params(ctx, kind, nd, ki, b["kernel_size"], b["stride"], b["padding"], b["dilation"], b["ceil_mode"], True)
        else:
            b = bind_args(ctx, _AVGPOOL_FN, {"stride": None, "padding": 0, "ceil_mode": False, "count_include_pad": True, "divisor_override": None})
            k, s, p, d = _pool_params(ctx, kind, nd, ki, b["kernel_size"], b["stride"], b["padding"], 1, b["ceil_mode"], b["count_include_pad"])
        pv = NEG_INF if kind == "max" else 0.0
        return window_spec(ctx, t, k, s, d, p, p, pv, ki,
                            {"type": "pool_fn", "kind": kind, "nd": nd, "bound": b})
    return h


def _pad_spec(ctx, a, t, pad: tuple, mode: str, value) -> TemporalSpec:
    rank = tensor_rank(ctx.in_shape(a))
    e = rank - 1 - t                       # distance of the time axis from the last dim
    pl = pr = 0
    if 2 * e + 1 < len(pad):
        pl, pr = pad[2 * e], pad[2 * e + 1]
    if isinstance(pl, Node) or isinstance(pr, Node):
        raise ctx.err("dynamic padding amounts are not supported")
    if (pl or pr) and mode != "constant":
        # A circular left pad is the end of the sequence, so its first output waits for the whole
        # stream; reflect / replicate (and a circular right pad) only need lookahead and a flush.
        why = "is not streamable" if mode == "circular" and pl else "is not supported in v1 (only constant)"
        raise ctx.err(f"pad mode '{mode}' along the time axis {why}")
    if pl < 0 or pr < 0:
        raise ctx.err("negative (cropping) pad along the time axis is not supported; slice instead")
    spec = window_spec(ctx, t, 1, 1, 1, pl, pr, 0.0 if value is None else float(value), None,
                        {"type": "pad", "pad": tuple(pad), "e": e, "mode": mode, "value": value})
    return spec


def _pad_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    b = bind_args(ctx, ["input", "pad", "mode", "value"], {"mode": "constant", "value": None})
    return _pad_spec(ctx, a, t, tuple(b["pad"]), b["mode"], b["value"])


def _pad_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    mode = "constant" if isinstance(m, (nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d)) else "non-constant"
    value = getattr(m, "value", 0.0)
    return _pad_spec(ctx, a, t, tuple(m.padding), mode, value)


def _unfold(ctx: NodeCtx) -> TemporalSpec:
    """Tensor.unfold(dimension, size, step): every window of `size` frames along `dimension` becomes a new trailing dim.

    Along the time axis that is a plain WINDOW (k = size, stride = step, no padding of its own), and what is done to the new
    window dim afterwards -- mean, var, max, median, any statistic -- is pointwise in time. Along another dim the time
    axis is untouched, so it is a layout op.
    """
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    b = bind_args(ctx, ["input", "dimension", "size", "step"], {})
    rank = tensor_rank(ctx.in_shape(a))
    if norm_dim(b["dimension"], rank) != t:
        return layout_spec(ctx)
    if ctx.out_time_dim != t:
        raise ctx.err("unfold moved the time axis")
    return window_spec(ctx, t, b["size"], b["step"], 1, 0, 0, 0.0, None, {"type": "unfold", "dim": t, "size": b["size"], "step": b["step"]})


def install(reg) -> None:
    """Register the conv / pool / pad handlers."""
    reg.method("unfold", _unfold)
    reg.function(F.pad, _pad_fn)
    reg.function(torch.conv1d, _conv_fn(1))
    reg.function(torch.conv2d, _conv_fn(2))
    reg.function(F.conv1d, _conv_fn(1))
    reg.function(F.conv2d, _conv_fn(2))
    reg.function(F.max_pool1d, _pool_fn("max", 1))
    reg.function(F.max_pool2d, _pool_fn("max", 2))
    reg.function(F.avg_pool1d, _pool_fn("avg", 1))
    reg.function(F.avg_pool2d, _pool_fn("avg", 2))
    reg.module(nn.Conv1d, _conv_module(1))
    reg.module(nn.Conv2d, _conv_module(2))
    reg.module(nn.MaxPool1d, _pool_module("max", 1))
    reg.module(nn.MaxPool2d, _pool_module("max", 2))
    reg.module(nn.AvgPool1d, _pool_module("avg", 1))
    reg.module(nn.AvgPool2d, _pool_module("avg", 2))
    for t in (nn.ConstantPad1d, nn.ConstantPad2d, nn.ZeroPad1d, nn.ZeroPad2d):
        reg.module(t, _pad_module)
