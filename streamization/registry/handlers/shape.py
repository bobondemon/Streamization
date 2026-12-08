"""Indexing, layout and shape arithmetic: getitem, getattr, size, int arithmetic, view."""
from __future__ import annotations

import operator
from typing import Optional

import torch
from torch.fx import Node

from ...errors import AxisTrackingError
from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import const_spec, elementwise_spec, layout_spec, length_slice_spec, norm_dim, single_time_input, tensor_rank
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
        if dyn and isinstance(idx, int):          # the time length itself, read off a tensor's shape
            return const_spec(ctx, dyn_time=True, length_of=spec_in.extra.get("shape_src"))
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
    if isinstance(sp, Node) and st in (None, 0) and step in (None, 1):
        return length_slice_spec(ctx, base, t, sp, rest_index)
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
        return const_spec(ctx, shape_of=t, rank=rank, shape_src=base.name)
    if attr in ("dtype", "device", "ndim", "is_cuda"):
        return const_spec(ctx)
    if attr in ("values", "indices"):              # the named fields of max / min / median (dim) results
        info = ctx.info(base)
        outs = info.spec.extra.get("outputs") if info is not None and info.spec is not None else None
        if outs is not None and len(outs) == 2 and isinstance(outs[0 if attr == "values" else 1], int):
            sel = outs[0 if attr == "values" else 1]
            return TemporalSpec(Kind.LAYOUT, time_dim=sel, out_time_dim=sel)
    raise ctx.err(f"getattr '{attr}' is not supported")


def _size(ctx: NodeCtx) -> TemporalSpec:
    base = ctx.node.args[0]
    t = ctx.in_time(base)
    d = ctx.arg(1, "dim", None)
    if t is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(base))
    if d is None:
        return const_spec(ctx, shape_of=t, rank=rank, shape_src=base.name)
    if norm_dim(d, rank) == t:
        return const_spec(ctx, dyn_time=True, length_of=base.name)
    return const_spec(ctx, dyn_time=False)


def _int_arith(ctx: NodeCtx) -> TemporalSpec:
    """operator.* on python ints (shape arithmetic) or on tensors (elementwise)."""
    if ctx.out_rank is not None:          # tensor result
        return elementwise_spec(ctx)
    dyn = any((ctx.info(a) is not None and ctx.info(a).spec.extra.get("dyn_time")) for a in ctx.arg_nodes())
    return const_spec(ctx, dyn_time=dyn)


def _prod(dims) -> int:
    out = 1
    for d in dims:
        out *= d
    return out


def time_merge_factor(in_shape, t_in: int, out_shape, t_out: int) -> Optional[int]:
    """f when a reshape merges the time axis with the f elements of the dims just inside it.

    Row-major, (P..., T, F..., R...) -> (P'..., T*f, R'...) with prod(P) == prod(P'),
    prod(F) == f and prod(R) == prod(R') puts input frame j's F block at output frames
    j*f .. j*f+f-1 and nothing else there: output frame o depends on input frame o // f,
    the nearest-upsample rule. This is the interleave of a sub-pixel (polyphase) conv.
    Merging time with the dims *outside* it (flatten(1) of (B, C, T)) is not this.
    """
    if not (isinstance(in_shape, tuple) and isinstance(out_shape, tuple)):
        return None
    if _prod(in_shape[:t_in]) != _prod(out_shape[:t_out]):
        return None
    T = in_shape[t_in]
    rest_out = _prod(out_shape[t_out + 1:])
    f = 1
    for m in range(t_in + 1, len(in_shape)):
        f *= in_shape[m]
        if out_shape[t_out] == T * f and _prod(in_shape[m + 1:]) == rest_out:
            return f if f > 1 else None
    return None


def _time_merge_spec(ctx: NodeCtx, rewrite_size: bool) -> Optional[TemporalSpec]:
    """Kind.UPSAMPLE for a reshape / flatten that interleaves time with inner dims, else None."""
    a, t = single_time_input(ctx)
    t_out = ctx.out_time_dim
    if a is None or t_out is None or isinstance(t_out, tuple):
        return None
    f = time_merge_factor(ctx.in_shape(a), t, ctx.out_shape, t_out)
    if f is None:
        return None
    return TemporalSpec(Kind.UPSAMPLE, time_dim=t, f=f, out_time_dim=t_out,
                        recipe_args={"type": "interleave", "f": f, "rewrite_size": rewrite_size})


def _fold_spec(ctx: NodeCtx, rewrite_size: bool) -> Optional[TemporalSpec]:
    """A reshape that folds time into the batch dim, keeps it folded, or unfolds it; None for any other reshape.

    Row-major, (P..., B, T, R...) -> (P'..., B*T, R'...) with prod(P) == prod(P') and prod(R) == prod(R')
    puts frame t of batch item b in row b*T + t: batch-major, so the rows of a chunk are *not* a stretch of
    the offline rows unless B == 1. The time-major fold (P..., T, B, R...) -> (P'..., T*B, R'...) of an
    nn.MultiheadAttention (its out-projection runs on (T*B, E)) puts it in row t*B + b instead. Either way such
    a "folded" tensor is only ever fed to ops that treat that dim as a batch -- every row (frame) on its own,
    the intra-frame RNN of a dual-path model -- until the inverse reshape brings time back, in the same order.
    The chunk's rows are then its own B*T_chunk frames in the same order, so the region streams as a pointwise
    op. The output is marked extra["folded"], and extra["fold_major"] ("batch" / "time") records the row order
    an unfold must restore; `axis.classify_graph` keeps anything that is not frame-wise out of the region.
    """
    a, t = single_time_input(ctx)
    t_out, b_out = ctx.out_time_dim, ctx.runs.batch_dim
    if a is None or t_out is None or isinstance(t_out, tuple):
        return None
    ia = ctx.info(a)
    fi, fo = ctx.in_shape(a), ctx.out_shape
    if not (isinstance(fi, tuple) and isinstance(fo, tuple)):
        return None
    extra = {"rewrite_time_size": rewrite_size}
    if not ia.spec.extra.get("folded"):
        b = ia.batch_dim
        if b is None or abs(b - t) != 1 or b_out != t_out:
            return None
        outer, inner = min(b, t), max(b, t)
        if _prod(fi[:outer]) == _prod(fo[:t_out]) and fo[t_out] == fi[b] * fi[t] \
                and _prod(fi[inner + 1:]) == _prod(fo[t_out + 1:]):
            major = "batch" if b < t else "time"
            return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=t_out,
                                extra={**extra, "folded": True, "fold_major": major, "fold": ("fold", b)})
        return None
    major = ia.spec.extra.get("fold_major", "batch")
    if b_out is not None and abs(b_out - t_out) == 1:
        outer, inner = min(b_out, t_out), max(b_out, t_out)
        if _prod(fi[:t]) == _prod(fo[:outer]) and fi[t] == fo[b_out] * fo[t_out] \
                and _prod(fi[t + 1:]) == _prod(fo[inner + 1:]):
            if ("batch" if b_out < t_out else "time") != major:
                raise ctx.err(f"unfolds a {major}-major fold of time into the batch dim in the other order")
            return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=t_out,
                                extra={**extra, "folded": False, "fold": ("unfold", b_out)})
    if b_out == t_out and fo[t_out] == fi[t] and _prod(fi[:t]) == _prod(fo[:t_out]) and _prod(fi[t + 1:]) == _prod(fo[t_out + 1:]):
        return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=t_out, extra={**extra, "folded": True, "fold_major": major})
    raise ctx.err("reshape of a tensor whose time axis is folded into the batch dim must keep that dim or "
                  "unfold it back into (batch, time)")


def _view(ctx: NodeCtx) -> TemporalSpec:
    folded = _fold_spec(ctx, rewrite_size=True)
    if folded is not None:
        return folded
    merged = _time_merge_spec(ctx, rewrite_size=True)
    if merged is not None:
        return merged
    spec = layout_spec(ctx)
    spec.extra["rewrite_time_size"] = True
    return spec


def _flatten(ctx: NodeCtx) -> TemporalSpec:
    """flatten / nn.Flatten: an interleave when it merges time with inner dims, a fold when it merges time
    with the batch dim next to it, else a layout op."""
    folded = _fold_spec(ctx, rewrite_size=False)
    if folded is not None:
        return folded
    merged = _time_merge_spec(ctx, rewrite_size=False)
    return merged if merged is not None else layout_spec(ctx)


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
    reg.function(torch.flatten, _flatten)
    reg.method("flatten", _flatten)
    reg.function(operator.getitem, _getitem)
    reg.function(getattr, _getattr)
    for m in _VIEW_METHODS:
        reg.method(m, _view)
    reg.method("size", _size)
    reg.method("dim", _dim_method)
    reg.method("numel", _numel_method)
    reg.method("__getitem__", _getitem)
