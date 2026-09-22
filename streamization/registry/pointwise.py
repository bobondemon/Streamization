"""Ops that are pointwise along time once their own dim is checked.

Reductions / softmax / cat with a `dim`, Linear, matmul, the norms, GLU and flatten.
"""
from __future__ import annotations

from ..errors import AxisTrackingError
from ..temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import (_const, _elementwise, _layout, _norm_dim, _single_time_input,
                      _tensor_rank)
from torch.fx import Node


def _dim_op(dim_pos: int, allow_none: bool = False, dim_name: str = "dim", is_cat: bool = False):
    def h(ctx: NodeCtx) -> TemporalSpec:
        if is_cat:
            tensors = list(ctx.node.args[0]) if len(ctx.node.args) > 0 else list(ctx.node.kwargs["tensors"])
            ta = [(x, ctx.in_time(x)) for x in tensors if isinstance(x, Node) and ctx.in_time(x) is not None]
        else:
            tensors = None
            ta = ctx.time_args()
        if not ta:
            return _const(ctx)
        a, t = ta[0]
        rank = _tensor_rank(ctx.in_shape(a))
        d = ctx.arg(dim_pos, dim_name, None)
        if d is None:
            if allow_none:
                return _elementwise(ctx, tensors, check_align=is_cat)
            raise ctx.err("reduction over all dims (including time) is not streamable")
        dims = d if isinstance(d, (tuple, list)) else (d,)
        for dd in dims:
            if isinstance(dd, Node):
                raise ctx.err("dynamic dim argument")
            if _norm_dim(dd, rank) == t:
                raise ctx.err("operates along the time axis (not streamable)")
        return _elementwise(ctx, tensors, check_align=is_cat)
    return h


def _linear(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    rank = _tensor_rank(ctx.in_shape(a))
    if t == rank - 1:
        raise ctx.err("Linear applied along the time axis")
    return _elementwise(ctx, [a])


def _matmul(ctx: NodeCtx) -> TemporalSpec:
    x, y = ctx.node.args[0], ctx.node.args[1]
    tx, ty = ctx.in_time(x), ctx.in_time(y)
    if tx is None and ty is None:
        return _const(ctx)
    rx = _tensor_rank(ctx.in_shape(x)) if isinstance(x, Node) else None
    ry = _tensor_rank(ctx.in_shape(y)) if isinstance(y, Node) else None
    if tx is not None and ty is not None:
        if tx >= rx - 2 or ty >= ry - 2 or rx - tx != ry - ty:
            raise ctx.err("matmul mixes the time axis of both operands")
    elif tx is not None and tx == rx - 1:
        raise ctx.err("matmul contracts over the time axis")
    elif ty is not None and ry >= 2 and ty == ry - 2:
        raise ctx.err("matmul contracts over the time axis")
    out_t = ctx.out_time_dim
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost in matmul")
    ta = [(n, tt) for n, tt in ((x, tx), (y, ty)) if tt is not None]
    kind = Kind.SYNC if len(ta) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
    spec.extra["time_inputs"] = [(n.name, tt) for n, tt in ta]
    return spec


def _batchnorm(ctx: NodeCtx) -> TemporalSpec:
    if ctx.module.training:
        raise ctx.err("BatchNorm in training mode uses batch statistics over time; call .eval()")
    return _elementwise(ctx)


def _layernorm_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    n = len(ctx.module.normalized_shape)
    rank = _tensor_rank(ctx.in_shape(a))
    if t >= rank - n:
        raise ctx.err("LayerNorm normalises over the time axis")
    return _elementwise(ctx, [a])


def _layernorm_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    ns = ctx.arg(1, "normalized_shape")
    n = len(ns) if isinstance(ns, (tuple, list)) else 1
    rank = _tensor_rank(ctx.in_shape(a))
    if t >= rank - n:
        raise ctx.err("layer_norm normalises over the time axis")
    return _elementwise(ctx, [a])


def _softmax_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    d = ctx.module.dim
    rank = _tensor_rank(ctx.in_shape(a))
    if d is None or _norm_dim(d, rank) == t:
        raise ctx.err("softmax along the time axis")
    return _elementwise(ctx, [a])


def _glu_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    rank = _tensor_rank(ctx.in_shape(a))
    if _norm_dim(ctx.module.dim, rank) == t:
        raise ctx.err("GLU splits along the time axis")
    return _elementwise(ctx, [a])


def _flatten_module(ctx: NodeCtx) -> TemporalSpec:
    return _layout(ctx)


def _output(ctx: NodeCtx) -> TemporalSpec:
    return TemporalSpec(Kind.LAYOUT, time_dim=None, out_time_dim=None, extra={"output": True})
