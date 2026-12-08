"""Transposed conv (overlap-add) and nearest upsample."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import batch_axis_spec, bind_args, const_spec, ntuple, single_time_input, spatial_index, tensor_rank


def convt_spec(ctx, t, k, s, d, p, op, ki, recipe_args) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONVT, time_dim=t, k_eff=d * (k - 1) + 1, s=s, p=p, op=op, kernel_index=ki,
                        out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec


def _convt_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        m = ctx.module
        if len(ctx.node.args) > 1 and ctx.node.args[1] is not None or "output_size" in ctx.node.kwargs:
            raise ctx.err("ConvTranspose with explicit output_size is not supported")
        rank = tensor_rank(ctx.in_shape(a))
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        return convt_spec(ctx, t, m.kernel_size[ki], m.stride[ki], m.dilation[ki], m.padding[ki],
                           m.output_padding[ki], ki, {"type": "convt_module", "nd": nd, "target": ctx.node.target})
    return h


_CONVT_FN_NAMES = ["input", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]


def _convt_fn(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        b = bind_args(ctx, _CONVT_FN_NAMES, {"bias": None, "stride": 1, "padding": 0, "output_padding": 0, "groups": 1, "dilation": 1})
        rank = tensor_rank(ctx.in_shape(a))
        framewise = batch_axis_spec(ctx, t, rank, nd)
        if framewise is not None:
            return framewise
        ki = spatial_index(ctx, t, rank, nd)
        wshape = ctx.in_shape(b["weight"])
        k = wshape[2 + ki]
        return convt_spec(ctx, t, k, ntuple(b["stride"], nd)[ki], ntuple(b["dilation"], nd)[ki],
                           ntuple(b["padding"], nd)[ki], ntuple(b["output_padding"], nd)[ki], ki,
                           {"type": "convt_fn", "nd": nd, "bound": b})
    return h


def upsample_spec(ctx, a, t, size, scale_factor, mode, align_corners, recipe_args) -> TemporalSpec:
    rank = tensor_rank(ctx.in_shape(a))
    framewise = batch_axis_spec(ctx, t, rank, rank - 2) if rank is not None else None
    if framewise is not None:                   # size and mode act within a frame
        return framewise
    if size is not None:
        raise ctx.err("Upsample/interpolate with explicit size is not streamable; use scale_factor")
    if mode not in ("nearest", "nearest-exact"):
        raise ctx.err(f"interpolate mode '{mode}' is not supported in v1 (only nearest / nearest-exact)")
    rank = tensor_rank(ctx.in_shape(a))
    nd = rank - 2
    ki = spatial_index(ctx, t, rank, nd)
    f = ntuple(scale_factor, nd)[ki]
    if float(f) != int(f) or int(f) < 1:
        raise ctx.err(f"time scale_factor {f} must be a positive integer")
    spec = TemporalSpec(Kind.UPSAMPLE, time_dim=t, f=int(f), kernel_index=ki, out_time_dim=ctx.out_time_dim, recipe_args=recipe_args)
    return spec


def _upsample_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    return upsample_spec(ctx, a, t, m.size, m.scale_factor, m.mode, m.align_corners,
                          {"type": "upsample_module", "target": ctx.node.target})


def _interpolate_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    b = bind_args(ctx, ["input", "size", "scale_factor", "mode", "align_corners", "recompute_scale_factor", "antialias"],
              {"size": None, "scale_factor": None, "mode": "nearest", "align_corners": None,
               "recompute_scale_factor": None, "antialias": False})
    return upsample_spec(ctx, a, t, b["size"], b["scale_factor"], b["mode"], b["align_corners"],
                          {"type": "interpolate_fn", "bound": b})


def install(reg) -> None:
    """Register the transposed-conv and upsample handlers."""
    reg.function(torch.conv_transpose1d, _convt_fn(1))
    reg.function(torch.conv_transpose2d, _convt_fn(2))
    reg.function(F.conv_transpose1d, _convt_fn(1))
    reg.function(F.conv_transpose2d, _convt_fn(2))
    reg.function(F.interpolate, _interpolate_fn)
    reg.function(F.upsample, _interpolate_fn)
    reg.module(nn.ConvTranspose1d, _convt_module(1))
    reg.module(nn.ConvTranspose2d, _convt_module(2))
    reg.module(nn.Upsample, _upsample_module)
