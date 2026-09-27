"""Indexing, layout and shape arithmetic: getitem, getattr, size, int arithmetic, view."""
from __future__ import annotations

import operator

import torch
from torch.fx import Node

from ...errors import AxisTrackingError
from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import const_spec, elementwise_spec, layout_spec, norm_dim, tensor_rank
from .names import _INT_ARITH_FNS, _VIEW_METHODS
from ..tables import P_FALLBACK


def _getitem(ctx: NodeCtx) -> TemporalSpec:
    base, idx = ctx.node.args[0], ctx.node.args[1]
    info = ctx.info(base)
    if info is None:
        return const_spec(ctx)
    spec_in = info.spec
    # tuple outputs (RNN) --------------------------------------------------------------
    outs = spec_in.extra.get("outputs")
    if outs is not None:
        if not isinstance(idx, int):
            raise ctx.err("only integer getitem on tuple outputs")
        sel = outs[idx]
        if isinstance(sel, (tuple, list)):
            spec = const_spec(ctx, outputs=list(sel))
            spec.extra["final_state"] = spec_in.extra.get("final_state_outputs", False)
            return spec
        if sel is None:
            spec = const_spec(ctx)
            spec.extra["final_state"] = spec_in.extra.get("final_state_outputs", False) or spec_in.extra.get("final_state", False)
            return spec
        return TemporalSpec(Kind.LAYOUT, time_dim=sel, out_time_dim=sel)
    # shape tuples ----------------------------------------------------------------------
    if spec_in.extra.get("shape_of") is not None:
        tdim = spec_in.extra["shape_of"]
        dyn = tdim is not None and (not isinstance(idx, int) or norm_dim(idx, spec_in.extra["rank"]) == tdim)
        return const_spec(ctx, dyn_time=dyn)
    if spec_in.kind is Kind.CONST and spec_in.extra.get("dyn_time"):
        return const_spec(ctx, dyn_time=True)
    # tensor indexing -------------------------------------------------------------------
    t = ctx.in_time(base)
    if t is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(base))
    items = idx if isinstance(idx, tuple) else (idx,)
    for it in items:
        if isinstance(it, Node):
            raise ctx.err("tensor-valued indexing is not supported")
        if isinstance(it, bool):
            raise ctx.err("boolean indexing is not supported")
    n_explicit = sum(1 for it in items if it is not None and it is not Ellipsis)
    expanded = []
    for it in items:
        if it is Ellipsis:
            expanded.extend([slice(None)] * (rank - n_explicit))
        else:
            expanded.append(it)
    if not any(it is Ellipsis for it in items):
        expanded.extend([slice(None)] * (rank - n_explicit))
    in_dim = 0
    time_item = slice(None)
    time_pos = None
    for pos, it in enumerate(expanded):
        if it is None:
            continue
        if in_dim == t:
            time_item = it
            time_pos = pos
        in_dim += 1
    rest = list(expanded)
    if time_pos is not None:
        rest[time_pos] = slice(None)
    rest_index = None if all(isinstance(r, slice) and r == slice(None) for r in rest) else tuple(rest)
    if isinstance(time_item, int):
        raise ctx.err("integer indexing on the time axis removes it")
    if not isinstance(time_item, slice):
        raise ctx.err("unsupported index on the time axis")
    st, sp, step = time_item.start, time_item.stop, time_item.step
    if any(isinstance(v, Node) for v in (st, sp, step)):
        raise ctx.err("slicing the time axis with a dynamic (data-dependent) bound is not streamable")
    if step not in (None, 1):
        raise ctx.err("strided slicing on the time axis is not supported")
    out_t = ctx.out_time_dim
    if st in (None, 0) and sp is None:
        if out_t is None:
            raise AxisTrackingError(ctx.name, "time axis lost in getitem")
        return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)
    if st is not None and st != 0 and sp is None:
        if st < 0:
            raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
        return TemporalSpec(Kind.CROP_HEAD, time_dim=t, crop=st, out_time_dim=out_t, extra={"rest_index": rest_index})
    if st in (None, 0) and sp is not None:
        if sp >= 0:
            raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
        return TemporalSpec(Kind.CROP_TAIL, time_dim=t, crop=-sp, out_time_dim=out_t, extra={"rest_index": rest_index})
    raise ctx.err("slicing the time axis with both start and stop is not supported")


def _getattr(ctx: NodeCtx) -> TemporalSpec:
    base, attr = ctx.node.args[0], ctx.node.args[1]
    if attr in ("T", "mT", "H", "mH"):
        return layout_spec(ctx)
    if attr == "shape":
        t = ctx.in_time(base)
        rank = tensor_rank(ctx.in_shape(base))
        return const_spec(ctx, shape_of=t, rank=rank)
    if attr in ("dtype", "device", "ndim", "is_cuda"):
        return const_spec(ctx)
    raise ctx.err(f"getattr '{attr}' is not supported")


def _size(ctx: NodeCtx) -> TemporalSpec:
    base = ctx.node.args[0]
    t = ctx.in_time(base)
    d = ctx.arg(1, "dim", None)
    if t is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(base))
    if d is None:
        return const_spec(ctx, shape_of=t, rank=rank)
    return const_spec(ctx, dyn_time=norm_dim(d, rank) == t)


def _int_arith(ctx: NodeCtx) -> TemporalSpec:
    """operator.* on python ints (shape arithmetic) or on tensors (elementwise)."""
    if ctx.out_rank is not None:          # tensor result
        return elementwise_spec(ctx)
    dyn = any((ctx.info(a) is not None and ctx.info(a).spec.extra.get("dyn_time")) for a in ctx.arg_nodes())
    return const_spec(ctx, dyn_time=dyn)


def _view(ctx: NodeCtx) -> TemporalSpec:
    spec = layout_spec(ctx)
    spec.extra["rewrite_time_size"] = True
    return spec


def _dim_method(ctx: NodeCtx) -> TemporalSpec:
    """x.dim() -- a rank, never time-varying."""
    return const_spec(ctx)


def _numel_method(ctx: NodeCtx) -> TemporalSpec:
    """x.numel() -- an int that varies with the sequence length if x carries time."""
    return const_spec(ctx, dyn_time=ctx.in_time(ctx.node.args[0]) is not None)

def install(reg) -> None:
    """Register indexing, shape arithmetic and the view-like reshapes.

    `torch.reshape` is also swept up by the layout list at P_FALLBACK; registering it here
    at P_BUILTIN is what makes `view` win, regardless of which install runs first. The
    difference matters: `view` sets extra["rewrite_time_size"], which the builder uses to
    substitute a live size() for the baked-in example length.
    """
    for f in _INT_ARITH_FNS:
        reg.function(f, _int_arith, priority=P_FALLBACK)
    reg.function(torch.reshape, _view)
    reg.function(operator.getitem, _getitem)
    reg.function(getattr, _getattr)
    for m in _VIEW_METHODS:
        reg.method(m, _view)
    reg.method("size", _size)
    reg.method("dim", _dim_method)
    reg.method("numel", _numel_method)
    reg.method("__getitem__", _getitem)
