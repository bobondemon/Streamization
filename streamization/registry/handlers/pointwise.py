"""Ops that are pointwise along time once their own dim is checked.

Reductions / softmax / cat with a `dim`, Linear, matmul, scaled_dot_product_attention, the norms, GLU and flatten.
"""
from __future__ import annotations

import operator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...errors import AxisTrackingError, UnsupportedOpError
from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import (bind_args, const_spec, elementwise_spec, forbidden, layout_spec, norm_dim,
                      single_time_input, tensor_rank)
from .names import (_BINARY_FNS, _BINARY_METHODS, _LAYOUT_FNS, _LAYOUT_METHODS,
                    _REDUCE_FNS, _REDUCE_METHODS, _SPLIT_FNS, _SPLIT_METHODS, _UNARY_FNS, _UNARY_METHODS,
                    _UNARY_MODULES)
from ..tables import P_FALLBACK
from ...ops.gated_scan import GATED_SCAN_OPS
from ...ops.linear_scan import LINEAR_SCAN_OPS
from torch.fx import Node


def _tensor_list(ctx: NodeCtx) -> list:
    """The tensors of cat / stack. A tuple node passed whole (`torch.cat(x.chunk(2, 1))`) is refused: its pieces are
    tracked one getitem at a time."""
    tensors = ctx.node.args[0] if len(ctx.node.args) > 0 else ctx.node.kwargs["tensors"]
    if isinstance(tensors, Node):
        raise ctx.err(f"takes the tuple '{tensors.name}' whole; index its pieces first")
    return list(tensors)


def _dim_op(dim_pos: int, allow_none: bool = False, dim_name: str = "dim", is_cat: bool = False, default_dim=None):
    """`default_dim` is the op's own default when the argument is omitted (ATen `glu` / `cat`)."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        if is_cat:
            tensors = _tensor_list(ctx)
            ta = [(x, ctx.in_time(x)) for x in tensors if isinstance(x, Node) and ctx.in_time(x) is not None]
        else:
            tensors = None
            ta = ctx.time_args()
        if not ta:
            return const_spec(ctx)
        a, t = ta[0]
        rank = tensor_rank(ctx.in_shape(a))
        d = ctx.arg(dim_pos, dim_name, default_dim)
        if isinstance(d, (tuple, list)) and len(d) == 0:
            d = None                    # an empty dim list reduces over every dim
        if d is None:
            if allow_none:
                return elementwise_spec(ctx, tensors, check_align=is_cat)
            raise ctx.err("reduction over all dims (including time) is not streamable")
        dims = d if isinstance(d, (tuple, list)) else (d,)
        for dd in dims:
            if isinstance(dd, Node):
                raise ctx.err("dynamic dim argument")
            if norm_dim(dd, rank) == t:
                raise ctx.err("operates along the time axis (not streamable)")
        if isinstance(ctx.runs.time_dim, tuple):        # max / min / median with a dim: (values, indices); split / chunk /
                                                        # unbind: one output per piece; all frame-wise
            spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=ctx.runs.time_dim[0])
            spec.extra["outputs"] = list(ctx.runs.time_dim)
            return spec
        return elementwise_spec(ctx, tensors, check_align=is_cat)
    return h


def _cumsum(ctx: NodeCtx) -> TemporalSpec:
    """cumsum along any dim but time is pointwise in time; along time it is a running sum -- causal, so it streams with
    one accumulator frame (Kind.SCAN). cumprod / cummax and the other scans over time stay rejected."""
    ta = ctx.time_args()
    if not ta:
        return const_spec(ctx)
    a, t = ta[0]
    d = ctx.arg(1, "dim")
    if isinstance(d, Node):
        raise ctx.err("dynamic dim argument")
    if norm_dim(d, tensor_rank(ctx.in_shape(a))) != t:
        return elementwise_spec(ctx)
    if ctx.out_time_dim is None:
        raise AxisTrackingError(ctx.name, "time axis lost in cumsum")
    return TemporalSpec(Kind.SCAN, time_dim=t, out_time_dim=ctx.out_time_dim,
                        recipe_args={"type": "cumsum", "dtype": ctx.arg(2, "dtype", None)})


def _linear_scan(ctx: NodeCtx) -> TemporalSpec:
    """streamization::linear_scan(x, decay, dim): a decaying running sum. Along time it is Kind.SCAN with the decay in the
    recipe args; along another dim it is pointwise in time."""
    ta = ctx.time_args()
    if not ta:
        return const_spec(ctx)
    a, t = ta[0]
    decay, d = ctx.arg(1, "decay"), ctx.arg(2, "dim")
    if isinstance(d, Node) or isinstance(decay, Node):
        raise ctx.err("dynamic decay / dim argument")
    if norm_dim(d, tensor_rank(ctx.in_shape(a))) != t:
        return elementwise_spec(ctx)
    if ctx.out_time_dim is None:
        raise AxisTrackingError(ctx.name, "time axis lost in linear_scan")
    return TemporalSpec(Kind.SCAN, time_dim=t, out_time_dim=ctx.out_time_dim,
                        recipe_args={"type": "linear_scan", "decay": float(decay)})


def _gated_scan(ctx: NodeCtx) -> TemporalSpec:
    """streamization::gated_scan(xa, dim): a running sum whose decay changes per frame, with x and its log-decay stacked
    along dim 0 of xa. Along time it is Kind.SCAN on the one packed input (the stack that built it aligned the pair); `dim`
    counts in x, so the time axis of xa is one further right than the output's. Along another dim it is pointwise in time."""
    ta = ctx.time_args()
    if not ta:
        return const_spec(ctx)
    a, t = ta[0]
    d = ctx.arg(1, "dim")
    if isinstance(d, Node):
        raise ctx.err("dynamic dim argument")
    if t == 0:
        raise ctx.err("time axis on the pair dim of the packed input")
    if norm_dim(d, tensor_rank(ctx.in_shape(a)) - 1) != t - 1:
        return elementwise_spec(ctx)
    if ctx.out_time_dim != t - 1:
        raise AxisTrackingError(ctx.name, "time axis lost in gated_scan")
    return TemporalSpec(Kind.SCAN, time_dim=t, out_time_dim=t - 1, recipe_args={"type": "gated_scan"})


def _stack(ctx: NodeCtx) -> TemporalSpec:
    """stack inserts a new axis at `dim` instead of joining along one, so no `dim` is along time: the
    right-aligned time positions of the inputs and the output are all that must agree."""
    tensors = _tensor_list(ctx)
    if not any(isinstance(x, Node) and ctx.in_time(x) is not None for x in tensors):
        return const_spec(ctx)
    return elementwise_spec(ctx, tensors, check_align=True)


def _linear(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(a))
    if t == rank - 1:
        raise ctx.err("Linear applied along the time axis")
    return elementwise_spec(ctx, [a])


def _matmul(ctx: NodeCtx) -> TemporalSpec:
    x, y = ctx.node.args[0], ctx.node.args[1]
    tx, ty = ctx.in_time(x), ctx.in_time(y)
    if tx is None and ty is None:
        return const_spec(ctx)
    rx = tensor_rank(ctx.in_shape(x)) if isinstance(x, Node) else None
    ry = tensor_rank(ctx.in_shape(y)) if isinstance(y, Node) else None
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


def _einsum_labels(equation: str, ranks: list) -> tuple:
    """Per-dim labels of every operand and of the output of an einsum `equation`.

    A letter labels its dim; the dims an ellipsis covers are labelled ('...', k), k counted from the right end of
    that ellipsis, because the ellipses of the operands broadcast right-aligned. An implicit output is torch's:
    the ellipsis, then the letters that occur once, in alphabetical order.
    """
    eq = equation.replace(" ", "")
    lhs, arrow, rhs = eq.partition("->")
    terms = lhs.split(",")
    if len(terms) != len(ranks):
        raise ValueError(f"equation has {len(terms)} operands, the call {len(ranks)}")

    def expand(term: str, rank: int) -> list:
        if "..." not in term:
            return list(term)
        head, tail = term.split("...")
        n = rank - len(head) - len(tail)
        return list(head) + [("...", k) for k in reversed(range(n))] + list(tail)

    ins = [expand(term, r) for term, r in zip(terms, ranks)]
    n_ell = max([sum(isinstance(l, tuple) for l in lab) for lab in ins] + [0])
    if not arrow:
        letters = [c for term in terms for c in term.replace(".", "")]
        rhs = ("..." if any("..." in term for term in terms) else "") + \
            "".join(sorted(c for c in set(letters) if letters.count(c) == 1))
    return ins, expand(rhs, len(rhs.replace("...", "")) + (n_ell if "..." in rhs else 0))


def _einsum(ctx: NodeCtx) -> TemporalSpec:
    """einsum, pointwise in time when the time axis only rides along as a batch dim.

    Exactly one operand may carry time, its time dim's label must occur once in it, reach the output, and meet no
    dim of another operand other than a broadcast one of size 1. A contracted, diagonal or paired time label
    would mix frames, and is refused. A grouped linear layer `einsum("...gh,gkh->...gk", x, W)` with time in
    the ellipsis streams; so does one with time under a letter of its own.
    """
    args = list(ctx.node.args)
    eq = args[0] if args else ctx.node.kwargs.get("equation")
    ops = args[1:] if len(args) > 1 else list(ctx.node.kwargs.get("tensors", ctx.node.kwargs.get("operands", [])))
    if len(ops) == 1 and isinstance(ops[0], (list, tuple)):       # einsum(eq, [a, b]) and aten.einsum(eq, tensors)
        ops = list(ops[0])
    ta = [(i, o, ctx.in_time(o)) for i, o in enumerate(ops) if isinstance(o, Node) and ctx.in_time(o) is not None]
    if not ta:
        return const_spec(ctx)
    if not isinstance(eq, str):
        raise ctx.err("einsum equation must be a constant string")
    if len(ta) > 1:
        raise ctx.err("einsum of more than one time-bearing operand")
    i, a, t = ta[0]
    shapes = [ctx.in_shape(o) if isinstance(o, Node) else None for o in ops]
    ranks = [tensor_rank(s) for s in shapes]
    if any(r is None for r in ranks):
        raise ctx.err("einsum operand of unknown rank")
    try:
        ins, out = _einsum_labels(eq, ranks)
    except ValueError as e:
        raise ctx.err(f"einsum equation '{eq}' does not match its operands ({e})")
    label = ins[i][t]
    if ins[i].count(label) > 1:
        raise ctx.err(f"einsum takes a diagonal over the time axis ('{eq}')")
    if label not in out:
        raise ctx.err(f"einsum contracts over the time axis ('{eq}')")
    for j, lab in enumerate(ins):
        if j != i and label in lab and shapes[j][lab.index(label)] != 1:
            raise ctx.err(f"einsum pairs the time axis with a dim of operand {j} ('{eq}')")
    out_t = ctx.out_time_dim
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost in einsum")
    if out_t != out.index(label):
        raise AxisTrackingError(ctx.name, f"einsum puts the time axis at dim {out.index(label)}, the probe at {out_t}")
    spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=out_t)
    spec.extra["time_inputs"] = [(a.name, t)]
    return spec


def lookup_spec(ctx: NodeCtx, table, index) -> TemporalSpec:
    """Rows of a table without time, picked by a time-bearing index: output frame j is table[index_j], pointwise.

    This is how `embedding` reads tokens, and how a positional table sliced by the length (`pe[:T]`) streams once
    the slice has become `index_select` by the frame index (see `streamization/positions.py`).
    """
    if not ctx.time_args():
        return const_spec(ctx)
    if isinstance(table, Node) and ctx.in_time(table) is not None:
        raise ctx.err("looks up rows of a time-bearing table (only a table without time, by a time-bearing index)")
    t = ctx.in_time(index)
    if t is None:
        raise ctx.err("lookup with a time-bearing argument other than the index")
    if ctx.out_time_dim is None:
        raise AxisTrackingError(ctx.name, "time axis lost in lookup")
    spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=ctx.out_time_dim)
    spec.extra["time_inputs"] = [(index.name, t)]
    return spec


def _embedding(ctx: NodeCtx) -> TemporalSpec:
    """torch.embedding(weight, indices, ...) and aten.embedding: the table comes first. (An exported max_norm is a
    separate in-place `embedding_renorm_` node, refused by `inplace.py`.)"""
    return lookup_spec(ctx, ctx.arg(0, "weight"), ctx.arg(1, "indices"))


def _embedding_fn(ctx: NodeCtx) -> TemporalSpec:
    """F.embedding(input, weight, padding_idx, max_norm, ...), which fx keeps as one call."""
    b = bind_args(ctx, ["input", "weight", "padding_idx", "max_norm"], {"padding_idx": None, "max_norm": None})
    if b["max_norm"] is not None:
        raise ctx.err("embedding with max_norm renormalises the table in place on every call")
    return lookup_spec(ctx, b["weight"], b["input"])


def _embedding_module(ctx: NodeCtx) -> TemporalSpec:
    if ctx.module.max_norm is not None:
        raise ctx.err("Embedding with max_norm renormalises the table in place on every call")
    return lookup_spec(ctx, None, ctx.arg(0, "input"))


def _index_select(ctx: NodeCtx) -> TemporalSpec:
    """index_select(input, dim, index), also as a method and as aten.index_select."""
    b = bind_args(ctx, ["input", "dim", "index"], {})
    if isinstance(b.get("dim"), Node):
        raise ctx.err("dynamic dim argument")
    return lookup_spec(ctx, b.get("input"), b.get("index"))


def _outer(ctx: NodeCtx) -> TemporalSpec:
    """outer(a, b) = a[:, None] * b[None, :]: pointwise along the time axis of the one vector that has it."""
    ta = ctx.time_args()
    if not ta:
        return const_spec(ctx)
    if len(ta) > 1:
        raise ctx.err("outer product of two time-bearing vectors")
    if ctx.out_time_dim is None:
        raise AxisTrackingError(ctx.name, "time axis lost in outer")
    spec = TemporalSpec(Kind.POINTWISE, time_dim=ta[0][1], out_time_dim=ctx.out_time_dim)
    spec.extra["time_inputs"] = [(ta[0][0].name, ta[0][1])]
    return spec


_SDPA_ARGS = ["query", "key", "value", "attn_mask", "dropout_p", "is_causal"]
_SDPA_DEFAULTS = {"attn_mask": None, "dropout_p": 0.0, "is_causal": False}


def _sdpa(ctx: NodeCtx) -> TemporalSpec:
    """scaled_dot_product_attention, streamable only when no frame attends to another frame.

    q / k / v are (..., L, E) / (..., S, E) / (..., S, Ev), the mask (..., L, S). Two layouts keep each output
    frame a function of its own input frame: time on a batch dim of every operand (attention within a frame,
    e.g. over frequency bins), or time on q's L dim with key / value free of time (each frame queries a fixed
    memory). Time on S means attending across frames: refused, the same as for nn.MultiheadAttention.
    """
    a = bind_args(ctx, _SDPA_ARGS, _SDPA_DEFAULTS)
    # Checked per role, not per node: q, k and v are often the same node (self-attention).
    roles = [(r, a[r]) for r in ("query", "key", "value", "attn_mask") if isinstance(a[r], Node)]
    timed = [(r, x, ctx.in_time(x)) for r, x in roles if ctx.in_time(x) is not None]
    if not timed:
        return const_spec(ctx)
    for r, x, t in timed:                               # rank minus time dim: 1 is E (or S), 2 is L (or S), >= 3 batch
        if r in ("key", "value") and tensor_rank(ctx.in_shape(x)) - t <= 2:
            why = ctx.node.meta.get("sdpa_band_rejected")     # set by sdpa_rewrite when a mask was not a band
            raise ctx.err("attention over the time axis is not streamable" + (f" ({why})" if why else ""))
    out_t, out_rank = ctx.out_time_dim, ctx.out_rank
    if out_t is None or out_rank is None:
        raise AxisTrackingError(ctx.name, "time axis lost in scaled_dot_product_attention")
    from_right = out_rank - out_t
    for r, x, t in timed:
        right = tensor_rank(ctx.in_shape(x)) - t
        if right == 1 or right != from_right:
            raise AxisTrackingError(ctx.name, f"input '{x.name}' time axis misaligned with output")
    if from_right == 2 and a["is_causal"]:              # the causal mask is anchored at frame 0 of the sequence
        raise ctx.err("is_causal over the time axis is not streamable")
    if not isinstance(a["dropout_p"], (int, float)) or a["dropout_p"] != 0:
        raise ctx.err("dropout_p != 0 (scaled_dot_product_attention applies dropout even in eval)")
    for r, x in roles:                                  # operands without time must broadcast along it
        if ctx.in_time(x) is not None or (from_right == 2 and r in ("key", "value")):
            continue                                    # key / value's S dim is not the output's L dim
        # Also catches enable_gqa with time on the heads dim: a fixed number of key heads would map query
        # head h to key head h // group, an absolute position.
        shp = ctx.in_shape(x)
        pos = tensor_rank(shp) - from_right
        if pos >= 0 and shp[pos] != 1:
            raise UnsupportedOpError(ctx.name, f"input '{x.name}' has no time axis but varies along it (size {shp[pos]})")
    ta = list({x.name: (x, t) for _, x, t in timed}.values())
    kind = Kind.SYNC if len(ta) > 1 else Kind.POINTWISE
    spec = TemporalSpec(kind, time_dim=ta[0][1], out_time_dim=out_t)
    spec.extra["time_inputs"] = [(x.name, t) for x, t in ta]
    return spec


def _batchnorm(ctx: NodeCtx) -> TemporalSpec:
    if ctx.module.training:
        raise ctx.err("BatchNorm in training mode uses batch statistics over time; call .eval()")
    return elementwise_spec(ctx)


def _batchnorm_fn(training_pos: int):
    """F.batch_norm / aten.batch_norm: only the input carries time; the [C] statistics broadcast along dim 1."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        if ctx.arg(training_pos, "training", False):
            raise ctx.err("batch_norm in training mode uses batch statistics over time; call .eval()")
        return elementwise_spec(ctx, [a])
    return h


def _layernorm_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    n = len(ctx.module.normalized_shape)
    rank = tensor_rank(ctx.in_shape(a))
    if t >= rank - n:
        raise ctx.err("LayerNorm normalises over the time axis")
    return elementwise_spec(ctx, [a])


def _layernorm_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    ns = ctx.arg(1, "normalized_shape")
    n = len(ns) if isinstance(ns, (tuple, list)) else 1
    rank = tensor_rank(ctx.in_shape(a))
    if t >= rank - n:
        raise ctx.err("layer_norm normalises over the time axis")
    return elementwise_spec(ctx, [a])


def _per_sample_norm(what: str, min_rank: int):
    """GroupNorm / InstanceNorm normalise every sample of dim 0 over all its dims >= 1 (GroupNorm: channel groups
    x every spatial dim; InstanceNorm: every spatial dim), so they are pointwise in time exactly when time is the
    batch dim -- frames folded into it, or a time-major layout. Time on any other dim is a statistic over frames.

    `min_rank`: the batched input rank (an unbatched InstanceNorm input treats dim 0 as channels).
    """
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        rank = tensor_rank(ctx.in_shape(a))
        if t != 0 or rank < min_rank:
            raise ctx.err(f"{what} normalises over time (only streamable when time is the batch dim, "
                          f"e.g. frames folded into it)")
        return elementwise_spec(ctx, [a])
    return h


def _softmax_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    d = ctx.module.dim
    rank = tensor_rank(ctx.in_shape(a))
    if d is None or norm_dim(d, rank) == t:
        raise ctx.err("softmax along the time axis")
    return elementwise_spec(ctx, [a])


def _glu_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(a))
    if norm_dim(ctx.module.dim, rank) == t:
        raise ctx.err("GLU splits along the time axis")
    return elementwise_spec(ctx, [a])


def _flatten_module(ctx: NodeCtx) -> TemporalSpec:
    from .shape import _flatten        # an interleave when it merges time with inner dims
    return _flatten(ctx)


def _output(ctx: NodeCtx) -> TemporalSpec:
    return TemporalSpec(Kind.LAYOUT, time_dim=None, out_time_dim=None, extra={"output": True})


def install(reg) -> None:
    """Register the broad pointwise/layout sweeps and the ops that take a `dim`.

    The sweeps go in at P_FALLBACK so that any specific handler -- `view` for reshape, a
    reduction for `max` -- wins over them whatever order the installs run in.
    """
    for f in _UNARY_FNS + _BINARY_FNS:
        reg.function(f, elementwise_spec, priority=P_FALLBACK)
    for f in _LAYOUT_FNS:
        reg.function(f, layout_spec, priority=P_FALLBACK)
    for m in _UNARY_METHODS + _BINARY_METHODS:
        reg.method(m, elementwise_spec, priority=P_FALLBACK)
    for m in _LAYOUT_METHODS:
        reg.method(m, layout_spec, priority=P_FALLBACK)

    for f, pos in _REDUCE_FNS.items():
        reg.function(f, _dim_op(pos))
    for m, pos in _REDUCE_METHODS.items():
        reg.method(m, _dim_op(pos))
    for f, pos in _SPLIT_FNS.items():
        reg.function(f, _dim_op(pos, default_dim=0))
    for m, pos in _SPLIT_METHODS.items():
        reg.method(m, _dim_op(pos, default_dim=0))
    for f in (torch.cat, torch.concat):
        reg.function(f, _dim_op(1, is_cat=True))
    reg.function(torch.stack, _stack)
    reg.function(torch.cumsum, _cumsum)
    for op in LINEAR_SCAN_OPS:                  # the overload and the packet: fx records whichever the caller wrote
        reg.function(op, _linear_scan)
    for op in GATED_SCAN_OPS:
        reg.function(op, _gated_scan)
    reg.method("cumsum", _cumsum)
    reg.function(torch.embedding, _embedding)
    reg.function(F.embedding, _embedding_fn)
    reg.module(nn.Embedding, _embedding_module)
    reg.function(torch.index_select, _index_select)
    reg.method("index_select", _index_select)
    for f in (torch.outer, torch.ger):
        reg.function(f, _outer)
    reg.method("outer", _outer)

    reg.function(torch.einsum, _einsum)
    reg.function(torch.matmul, _matmul)
    reg.function(operator.matmul, _matmul)
    reg.method("matmul", _matmul)
    reg.method("__matmul__", _matmul)
    reg.function(F.scaled_dot_product_attention, _sdpa)
    reg.function(F.linear, _linear)
    reg.function(F.layer_norm, _layernorm_fn)
    reg.function(F.batch_norm, _batchnorm_fn(5))
    reg.function(F.group_norm, _per_sample_norm("GroupNorm", 2))
    reg.function(F.instance_norm, _per_sample_norm("InstanceNorm", 3))

    reg.module(nn.GroupNorm, _per_sample_norm("GroupNorm", 2))
    reg.module(nn.InstanceNorm1d, _per_sample_norm("InstanceNorm", 3))
    reg.module(nn.InstanceNorm2d, _per_sample_norm("InstanceNorm", 4))
    reg.module(nn.Linear, _linear)
    reg.module(nn.Bilinear, forbidden("Bilinear not supported"))
    reg.module(nn.modules.batchnorm._BatchNorm, _batchnorm)
    reg.module(nn.LayerNorm, _layernorm_module)
    reg.module(nn.Softmax, _softmax_module)
    reg.module(nn.LogSoftmax, _softmax_module)
    reg.module(nn.Flatten, _flatten_module)
    reg.module(nn.Unflatten, _flatten_module)
    reg.module(nn.GLU, _glu_module)
    reg.module(_UNARY_MODULES, elementwise_spec, priority=P_FALLBACK)
