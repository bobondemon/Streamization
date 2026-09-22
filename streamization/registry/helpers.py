"""Spec constructors and argument helpers shared by every handler family.

This module is a strict leaf: it imports nothing from its siblings, so the handler modules
can all depend on it without creating an import cycle.
"""
from __future__ import annotations

from typing import Callable, Optional

from torch.fx import Node

from ..errors import AxisTrackingError, UnsupportedOpError
from ..temporal import Kind, TemporalSpec
from .context import NodeCtx


def ntuple(v, n: int) -> tuple:
    if isinstance(v, (tuple, list)):
        if len(v) == 1 and n > 1:
            return tuple(v) * n
        return tuple(v)
    return (v,) * n


def norm_dim(d: int, rank: int) -> int:
    return d + rank if d < 0 else d


def tensor_rank(shape) -> Optional[int]:
    return len(shape) if isinstance(shape, tuple) and all(isinstance(d, int) for d in shape) else None


def single_time_input(ctx: NodeCtx):
    """Return (node, t) for the unique time-bearing input, or (None, None)."""
    ta = ctx.time_args()
    if not ta:
        return None, None
    nodes = {a.name for a, _ in ta}
    if len(nodes) > 1:
        raise ctx.err("more than one time-bearing input for a single-input op")
    return ta[0]


def const_spec(ctx: NodeCtx, **extra) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONST, time_dim=None, out_time_dim=None)
    spec.extra.update(extra)
    return spec


def elementwise_spec(ctx: NodeCtx, tensors: Optional[list] = None, check_align: bool = True) -> TemporalSpec:
    """Pointwise op over any number of (broadcasting) tensor inputs."""
    ta = ctx.time_args() if tensors is None else [(a, ctx.in_time(a)) for a in tensors if ctx.in_time(a) is not None]
    if not ta:
        return const_spec(ctx)
    out_t = ctx.out_time_dim
    out_rank = ctx.out_rank
    if out_t is None or out_rank is None:
        raise AxisTrackingError(ctx.name, "time axis lost in elementwise op")
    # every time-bearing input must sit at the same right-aligned position
    for a, t in ta:
        r = tensor_rank(ctx.in_shape(a))
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    # non-time tensor inputs must broadcast (size 1 / absent) along time
    for a in (ctx.arg_nodes() if (tensors is None and check_align) else [x for x in (tensors or []) if isinstance(x, Node)]):
        if ctx.in_time(a) is None:
            shp = ctx.in_shape(a)
            r = tensor_rank(shp)
            if r is None:
                continue
            pos = r - (out_rank - out_t)
            if pos >= 0 and shp[pos] != 1:
                raise UnsupportedOpError(ctx.name, f"input '{a.name}' has no time axis but varies along it (size {shp[pos]})")
    names = {a.name for a, _ in ta}
    kind = Kind.SYNC if len(names) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
    spec.extra["time_inputs"] = [(a.name, t) for a, t in ta]
    return spec


def layout_spec(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    out_t = ctx.out_time_dim
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost / merged by layout op")
    return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)


def forbidden(reason: str) -> Callable:
    def h(ctx: NodeCtx) -> TemporalSpec:
        if not ctx.time_args():
            return const_spec(ctx)
        raise ctx.err(reason)
    return h


def spatial_index(ctx: NodeCtx, t: int, rank: int, nd: int) -> int:
    """Index of the time axis within the trailing nd spatial dims."""
    if t < rank - nd:
        raise ctx.err(f"time axis {t} is not a spatial axis of a {nd}d op (rank {rank})")
    return t - (rank - nd)


def bind_args(ctx: NodeCtx, names: list, defaults: dict, skip: int = 0) -> dict:
    """Bind positional/keyword args of a functional call to names."""
    out = dict(defaults)
    for i, n in enumerate(names):
        if i + skip < len(ctx.node.args):
            out[n] = ctx.node.args[i + skip]
        elif n in ctx.node.kwargs:
            out[n] = ctx.node.kwargs[n]
    return out
