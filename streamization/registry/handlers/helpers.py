"""Spec constructors and argument helpers shared by every handler family.

This module imports nothing from the op modules (only `context`), so all of them may depend
on it without creating an import cycle.
"""
from __future__ import annotations

from typing import Callable, Optional

from torch.fx import Node

from ...errors import AxisTrackingError, UnsupportedOpError
from ...temporal import Kind, TemporalSpec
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


def length_slice_spec(ctx: NodeCtx, src: Node, t: int, stop, rest_index=None) -> TemporalSpec:
    """x[..., :n] along time where n is the time length of a tensor (`y.shape[t]`, `y.size(t)`, ATen `sym_size`), as in
    `conv(y)[..., :y.shape[-1]]`. When the two probe runs drop the same number of frames c, it is the constant crop
    `x[..., :-c]` (CROP_TAIL, c >= 0). That holds for every length only if neither tensor was resampled on the way, which
    the analysis checks (`analysis._check_length_slice`). A bound computed from a length (n - 2, n // 2) stays refused."""
    info = ctx.info(stop) if isinstance(stop, Node) else None
    read = info.spec.extra.get("length_of") if info is not None and info.spec is not None else None
    if read is None:
        raise ctx.err("slicing the time axis with a dynamic (data-dependent) bound is not streamable")
    out_t = ctx.out_time_dim
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost in slice")
    crops = {ctx.in_shape(src, run)[t] - getattr(ctx.runs, run)[out_t] for run in ("base", "longer")}
    if len(crops) != 1 or min(crops) < 0:
        raise ctx.err(f"slices the time axis to the length of '{read}', which is not a constant number of frames shorter")
    return TemporalSpec(Kind.CROP_TAIL, time_dim=t, crop=crops.pop(), out_time_dim=out_t,
                        extra={"rest_index": rest_index, "length_of": read})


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


def batch_axis_spec(ctx: NodeCtx, t: int, rank: Optional[int], nd: int) -> Optional[TemporalSpec]:
    """POINTWISE when the time axis is the batch dim of an nd-spatial op (conv, pool, upsample), else None.

    A conv treats its batch rows independently, so with time there every frame is processed on its own and
    the op is pointwise in time, whatever it does along its spatial dims. This is how the cross-band path of a
    dual-path or SpatialNet-style model runs: time folded into the batch (handlers/shape.py `_fold_spec`), a
    conv along frequency on every frame. Its padding, stride and kernel all act within one frame.
    """
    if rank is None or rank != nd + 2 or t != 0:
        return None
    if ctx.out_time_dim != 0:
        raise AxisTrackingError(ctx.name, "time axis left the batch dim of a frame-wise op")
    return TemporalSpec(Kind.POINTWISE, time_dim=0, out_time_dim=0)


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
