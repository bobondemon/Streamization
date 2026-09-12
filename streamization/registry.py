"""Per-op extraction of TemporalSpec.

Each handler receives a NodeCtx (node + already classified inputs + shapes from the
multi-run ShapeProp) and returns a TemporalSpec, or raises UnsupportedOpError.
"""
from __future__ import annotations

import operator
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import Node
from torch.utils._pytree import tree_flatten

from .errors import AxisTrackingError, UnsupportedOpError
from .temporal import Kind, NodeInfo, TemporalSpec

NEG_INF = float("-inf")

# --------------------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------------------


class NodeCtx:
    """Everything a handler may need about one node."""

    def __init__(self, node: Node, gm, infos: dict, runs):
        self.node = node
        self.gm = gm
        self.infos = infos
        self.runs = runs            # ShapeRuns for this node (see axis.py)

    # ---- basic ---------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.node.name

    @property
    def module(self) -> nn.Module:
        return self.gm.get_submodule(self.node.target)

    def err(self, reason: str) -> UnsupportedOpError:
        return UnsupportedOpError(self.node.name, reason)

    # ---- inputs --------------------------------------------------------------------
    def info(self, arg) -> Optional[NodeInfo]:
        if isinstance(arg, Node):
            return self.infos[arg.name]
        return None

    def in_time(self, arg) -> Optional[int]:
        """Time dim of an input node's output (None if it carries no time axis)."""
        info = self.info(arg)
        if info is None or info.spec is None:
            return None
        if info.spec.extra.get("outputs") is not None:
            raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
        return info.spec.out_time_dim

    def in_shape(self, arg, run: str = "base") -> Optional[tuple]:
        info = self.info(arg)
        if info is None:
            return None
        return getattr(self.infos[arg.name].spec.extra["runs"], run)

    def arg_nodes(self) -> list:
        leaves, _ = tree_flatten((self.node.args, self.node.kwargs))
        return [l for l in leaves if isinstance(l, Node)]

    def time_args(self) -> list:
        """[(node, time_dim)] for every input node that carries a time axis."""
        out = []
        for a in self.arg_nodes():
            t = self.in_time(a)
            if t is not None:
                out.append((a, t))
        return out

    # ---- outputs (from shape runs) --------------------------------------------------
    @property
    def out_shape(self):
        return self.runs.base

    @property
    def out_time_dim(self):
        return self.runs.time_dim

    @property
    def out_rank(self) -> Optional[int]:
        s = self.runs.base
        return len(s) if isinstance(s, tuple) and all(isinstance(d, int) for d in s) else None

    def arg(self, i: int, name: str = None, default=None):
        if i < len(self.node.args):
            return self.node.args[i]
        if name is not None and name in self.node.kwargs:
            return self.node.kwargs[name]
        return default


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _ntuple(v, n: int) -> tuple:
    if isinstance(v, (tuple, list)):
        if len(v) == 1 and n > 1:
            return tuple(v) * n
        return tuple(v)
    return (v,) * n


def _norm_dim(d: int, rank: int) -> int:
    return d + rank if d < 0 else d


def _tensor_rank(shape) -> Optional[int]:
    return len(shape) if isinstance(shape, tuple) and all(isinstance(d, int) for d in shape) else None


def _single_time_input(ctx: NodeCtx):
    """Return (node, t) for the unique time-bearing input, or (None, None)."""
    ta = ctx.time_args()
    if not ta:
        return None, None
    nodes = {a.name for a, _ in ta}
    if len(nodes) > 1:
        raise ctx.err("more than one time-bearing input for a single-input op")
    return ta[0]


def _const(ctx: NodeCtx, **extra) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONST, time_dim=None, out_time_dim=None)
    spec.extra.update(extra)
    return spec


def _elementwise(ctx: NodeCtx, tensors: Optional[list] = None, check_align: bool = True) -> TemporalSpec:
    """Pointwise op over any number of (broadcasting) tensor inputs."""
    ta = ctx.time_args() if tensors is None else [(a, ctx.in_time(a)) for a in tensors if ctx.in_time(a) is not None]
    if not ta:
        return _const(ctx)
    out_t = ctx.out_time_dim
    out_rank = ctx.out_rank
    if out_t is None or out_rank is None:
        raise AxisTrackingError(ctx.name, "time axis lost in elementwise op")
    # every time-bearing input must sit at the same right-aligned position
    for a, t in ta:
        r = _tensor_rank(ctx.in_shape(a))
        if check_align and r - t != out_rank - out_t:
            raise AxisTrackingError(ctx.name, f"input '{a.name}' time axis misaligned with output")
    # non-time tensor inputs must broadcast (size 1 / absent) along time
    for a in (ctx.arg_nodes() if (tensors is None and check_align) else [x for x in (tensors or []) if isinstance(x, Node)]):
        if ctx.in_time(a) is None:
            shp = ctx.in_shape(a)
            r = _tensor_rank(shp)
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


def _layout(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    out_t = ctx.out_time_dim
    if out_t is None:
        raise AxisTrackingError(ctx.name, "time axis lost / merged by layout op")
    return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)


def _forbidden(reason: str) -> Callable:
    def h(ctx: NodeCtx) -> TemporalSpec:
        if not ctx.time_args():
            return _const(ctx)
        raise ctx.err(reason)
    return h


def _spatial_index(ctx: NodeCtx, t: int, rank: int, nd: int) -> int:
    """Index of the time axis within the trailing nd spatial dims."""
    if t < rank - nd:
        raise ctx.err(f"time axis {t} is not a spatial axis of a {nd}d op (rank {rank})")
    return t - (rank - nd)


def _bind(ctx: NodeCtx, names: list, defaults: dict, skip: int = 0) -> dict:
    """Bind positional/keyword args of a functional call to names."""
    out = dict(defaults)
    for i, n in enumerate(names):
        if i + skip < len(ctx.node.args):
            out[n] = ctx.node.args[i + skip]
        elif n in ctx.node.kwargs:
            out[n] = ctx.node.kwargs[n]
    return out


# --------------------------------------------------------------------------------------
# window ops: conv / pool / pad
# --------------------------------------------------------------------------------------


def _window_spec(ctx, t, k, s, d, pl, pr, pad_value, ki, compute) -> TemporalSpec:
    spec = TemporalSpec(Kind.WINDOW, time_dim=t, k_eff=d * (k - 1) + 1, s=s, pl=pl, pr=pr,
                        pad_value=pad_value, kernel_index=ki, out_time_dim=ctx.out_time_dim, compute=compute)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec


def _conv_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        m = ctx.module
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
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
        return _window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki,
                            {"type": "conv_module", "nd": nd, "target": ctx.node.target})
    return h


_CONV_FN_NAMES = ["input", "weight", "bias", "stride", "padding", "dilation", "groups"]


def _conv_fn(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        b = _bind(ctx, _CONV_FN_NAMES, {"bias": None, "stride": 1, "padding": 0, "dilation": 1, "groups": 1})
        if b["input"] is not a:
            raise ctx.err("time axis must be on the conv input, not the weight")
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
        wshape = ctx.in_shape(b["weight"])
        if wshape is None:
            raise ctx.err("conv weight must be a graph node (get_attr)")
        k = wshape[2 + ki]
        s = _ntuple(b["stride"], nd)[ki]
        d = _ntuple(b["dilation"], nd)[ki]
        pad = b["padding"]
        if isinstance(pad, str):
            if pad == "valid":
                pl = pr = 0
            else:
                if s != 1:
                    raise ctx.err("padding='same' with stride != 1")
                total = d * (k - 1)
                pl, pr = total // 2, total - total // 2
        else:
            pl = pr = _ntuple(pad, nd)[ki]
        return _window_spec(ctx, t, k, s, d, pl, pr, 0.0, ki,
                            {"type": "conv_fn", "nd": nd, "bound": b})
    return h


def _pool_params(ctx, kind, nd, ki, kernel, stride, padding, dilation, ceil_mode, count_include_pad):
    k = _ntuple(kernel, nd)[ki]
    s = _ntuple(kernel if stride is None else stride, nd)[ki]
    p = _ntuple(padding, nd)[ki]
    d = _ntuple(dilation, nd)[ki]
    if ceil_mode:
        raise ctx.err("ceil_mode=True pooling is not streamable")
    if kind == "avg" and not count_include_pad and p > 0:
        raise ctx.err("AvgPool with count_include_pad=False and time padding > 0 is not streamable")
    return k, s, p, d


def _pool_module(kind: str, nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        m = ctx.module
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
        dil = getattr(m, "dilation", 1)
        cip = getattr(m, "count_include_pad", True)
        if getattr(m, "return_indices", False):
            raise ctx.err("return_indices=True not supported")
        k, s, p, d = _pool_params(ctx, kind, nd, ki, m.kernel_size, m.stride, m.padding, dil, m.ceil_mode, cip)
        pv = NEG_INF if kind == "max" else 0.0
        return _window_spec(ctx, t, k, s, d, p, p, pv, ki,
                            {"type": "pool_module", "kind": kind, "nd": nd, "target": ctx.node.target})
    return h


_MAXPOOL_FN = ["input", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
_AVGPOOL_FN = ["input", "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"]


def _pool_fn(kind: str, nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
        if kind == "max":
            b = _bind(ctx, _MAXPOOL_FN, {"stride": None, "padding": 0, "dilation": 1, "ceil_mode": False, "return_indices": False})
            if b["return_indices"]:
                raise ctx.err("return_indices=True not supported")
            k, s, p, d = _pool_params(ctx, kind, nd, ki, b["kernel_size"], b["stride"], b["padding"], b["dilation"], b["ceil_mode"], True)
        else:
            b = _bind(ctx, _AVGPOOL_FN, {"stride": None, "padding": 0, "ceil_mode": False, "count_include_pad": True, "divisor_override": None})
            k, s, p, d = _pool_params(ctx, kind, nd, ki, b["kernel_size"], b["stride"], b["padding"], 1, b["ceil_mode"], b["count_include_pad"])
        pv = NEG_INF if kind == "max" else 0.0
        return _window_spec(ctx, t, k, s, d, p, p, pv, ki,
                            {"type": "pool_fn", "kind": kind, "nd": nd, "bound": b})
    return h


def _pad_spec(ctx, a, t, pad: tuple, mode: str, value) -> TemporalSpec:
    rank = _tensor_rank(ctx.in_shape(a))
    e = rank - 1 - t                       # distance of the time axis from the last dim
    pl = pr = 0
    if 2 * e + 1 < len(pad):
        pl, pr = pad[2 * e], pad[2 * e + 1]
    if isinstance(pl, Node) or isinstance(pr, Node):
        raise ctx.err("dynamic padding amounts are not supported")
    if (pl or pr) and mode != "constant":
        raise ctx.err(f"pad mode '{mode}' along the time axis is not streamable")
    if pl < 0 or pr < 0:
        raise ctx.err("negative (cropping) pad along the time axis is not supported; slice instead")
    spec = _window_spec(ctx, t, 1, 1, 1, pl, pr, 0.0 if value is None else float(value), None,
                        {"type": "pad", "pad": tuple(pad), "e": e, "mode": mode, "value": value})
    return spec


def _pad_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    b = _bind(ctx, ["input", "pad", "mode", "value"], {"mode": "constant", "value": None})
    return _pad_spec(ctx, a, t, tuple(b["pad"]), b["mode"], b["value"])


def _pad_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    m = ctx.module
    mode = "constant" if isinstance(m, (nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d)) else "non-constant"
    value = getattr(m, "value", 0.0)
    return _pad_spec(ctx, a, t, tuple(m.padding), mode, value)


# --------------------------------------------------------------------------------------
# transposed conv / upsample
# --------------------------------------------------------------------------------------


def _convt_spec(ctx, t, k, s, d, p, op, ki, compute) -> TemporalSpec:
    spec = TemporalSpec(Kind.CONVT, time_dim=t, k_eff=d * (k - 1) + 1, s=s, p=p, op=op, kernel_index=ki,
                        out_time_dim=ctx.out_time_dim, compute=compute)
    spec.extra["k"] = k
    spec.extra["d"] = d
    return spec


def _convt_module(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        m = ctx.module
        if len(ctx.node.args) > 1 and ctx.node.args[1] is not None or "output_size" in ctx.node.kwargs:
            raise ctx.err("ConvTranspose with explicit output_size is not supported")
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
        return _convt_spec(ctx, t, m.kernel_size[ki], m.stride[ki], m.dilation[ki], m.padding[ki],
                           m.output_padding[ki], ki, {"type": "convt_module", "nd": nd, "target": ctx.node.target})
    return h


_CONVT_FN_NAMES = ["input", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]


def _convt_fn(nd: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = _single_time_input(ctx)
        if a is None:
            return _const(ctx)
        b = _bind(ctx, _CONVT_FN_NAMES, {"bias": None, "stride": 1, "padding": 0, "output_padding": 0, "groups": 1, "dilation": 1})
        rank = _tensor_rank(ctx.in_shape(a))
        ki = _spatial_index(ctx, t, rank, nd)
        wshape = ctx.in_shape(b["weight"])
        k = wshape[2 + ki]
        return _convt_spec(ctx, t, k, _ntuple(b["stride"], nd)[ki], _ntuple(b["dilation"], nd)[ki],
                           _ntuple(b["padding"], nd)[ki], _ntuple(b["output_padding"], nd)[ki], ki,
                           {"type": "convt_fn", "nd": nd, "bound": b})
    return h


def _upsample_spec(ctx, a, t, size, scale_factor, mode, align_corners, compute) -> TemporalSpec:
    if size is not None:
        raise ctx.err("Upsample/interpolate with explicit size is not streamable; use scale_factor")
    if mode not in ("nearest", "nearest-exact"):
        raise ctx.err(f"interpolate mode '{mode}' is not supported in v1 (only nearest / nearest-exact)")
    rank = _tensor_rank(ctx.in_shape(a))
    nd = rank - 2
    ki = _spatial_index(ctx, t, rank, nd)
    f = _ntuple(scale_factor, nd)[ki]
    if float(f) != int(f) or int(f) < 1:
        raise ctx.err(f"time scale_factor {f} must be a positive integer")
    spec = TemporalSpec(Kind.UPSAMPLE, time_dim=t, f=int(f), kernel_index=ki, out_time_dim=ctx.out_time_dim, compute=compute)
    return spec


def _upsample_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    m = ctx.module
    return _upsample_spec(ctx, a, t, m.size, m.scale_factor, m.mode, m.align_corners,
                          {"type": "upsample_module", "target": ctx.node.target})


def _interpolate_fn(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    b = _bind(ctx, ["input", "size", "scale_factor", "mode", "align_corners", "recompute_scale_factor", "antialias"],
              {"size": None, "scale_factor": None, "mode": "nearest", "align_corners": None,
               "recompute_scale_factor": None, "antialias": False})
    return _upsample_spec(ctx, a, t, b["size"], b["scale_factor"], b["mode"], b["align_corners"],
                          {"type": "interpolate_fn", "bound": b})


# --------------------------------------------------------------------------------------
# RNN
# --------------------------------------------------------------------------------------


def _rnn_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = _single_time_input(ctx)
    if a is None:
        return _const(ctx)
    m = ctx.module
    if m.bidirectional:
        raise ctx.err("bidirectional RNN is not streamable")
    rank = _tensor_rank(ctx.in_shape(a))
    expected_t = (1 if m.batch_first else 0) if rank == 3 else 0
    if t != expected_t:
        raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={m.batch_first}), got {t}")
    h0 = ctx.arg(1, "hx", None)
    h0_attr = None
    if h0 is not None:
        leaves, _ = tree_flatten(h0)
        for l in leaves:
            if not (isinstance(l, Node) and l.op == "get_attr"):
                raise ctx.err("RNN initial state must be None or a constant attribute")
        h0_attr = h0
    is_lstm = isinstance(m, nn.LSTM)
    spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=m.batch_first, out_time_dim=t,
                        compute={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
    spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
    spec.extra["final_state_outputs"] = True
    spec.extra["h0"] = h0_attr
    return spec


# --------------------------------------------------------------------------------------
# layout / indexing / shape ints
# --------------------------------------------------------------------------------------


def _getitem(ctx: NodeCtx) -> TemporalSpec:
    base, idx = ctx.node.args[0], ctx.node.args[1]
    info = ctx.info(base)
    if info is None:
        return _const(ctx)
    spec_in = info.spec
    # tuple outputs (RNN) --------------------------------------------------------------
    outs = spec_in.extra.get("outputs")
    if outs is not None:
        if not isinstance(idx, int):
            raise ctx.err("only integer getitem on tuple outputs")
        sel = outs[idx]
        if isinstance(sel, (tuple, list)):
            spec = _const(ctx, outputs=list(sel))
            spec.extra["final_state"] = spec_in.extra.get("final_state_outputs", False)
            return spec
        if sel is None:
            spec = _const(ctx)
            spec.extra["final_state"] = spec_in.extra.get("final_state_outputs", False) or spec_in.extra.get("final_state", False)
            return spec
        return TemporalSpec(Kind.LAYOUT, time_dim=sel, out_time_dim=sel)
    # shape tuples ----------------------------------------------------------------------
    if spec_in.extra.get("shape_of") is not None:
        tdim = spec_in.extra["shape_of"]
        dyn = tdim is not None and (not isinstance(idx, int) or _norm_dim(idx, spec_in.extra["rank"]) == tdim)
        return _const(ctx, dyn_time=dyn)
    if spec_in.kind is Kind.CONST and spec_in.extra.get("dyn_time"):
        return _const(ctx, dyn_time=True)
    # tensor indexing -------------------------------------------------------------------
    t = ctx.in_time(base)
    if t is None:
        return _const(ctx)
    rank = _tensor_rank(ctx.in_shape(base))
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
        return _layout(ctx)
    if attr == "shape":
        t = ctx.in_time(base)
        rank = _tensor_rank(ctx.in_shape(base))
        return _const(ctx, shape_of=t, rank=rank)
    if attr in ("dtype", "device", "ndim", "is_cuda"):
        return _const(ctx)
    raise ctx.err(f"getattr '{attr}' is not supported")


def _size(ctx: NodeCtx) -> TemporalSpec:
    base = ctx.node.args[0]
    t = ctx.in_time(base)
    d = ctx.arg(1, "dim", None)
    if t is None:
        return _const(ctx)
    rank = _tensor_rank(ctx.in_shape(base))
    if d is None:
        return _const(ctx, shape_of=t, rank=rank)
    return _const(ctx, dyn_time=_norm_dim(d, rank) == t)


def _int_arith(ctx: NodeCtx) -> TemporalSpec:
    """operator.* on python ints (shape arithmetic) or on tensors (elementwise)."""
    if ctx.out_rank is not None:          # tensor result
        return _elementwise(ctx)
    dyn = any((ctx.info(a) is not None and ctx.info(a).spec.extra.get("dyn_time")) for a in ctx.arg_nodes())
    return _const(ctx, dyn_time=dyn)


def _view(ctx: NodeCtx) -> TemporalSpec:
    spec = _layout(ctx)
    spec.extra["rewrite_time_size"] = True
    return spec


# --------------------------------------------------------------------------------------
# ops with a `dim`
# --------------------------------------------------------------------------------------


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


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------

_UNARY_FNS = [
    torch.relu, F.relu, torch.relu_, F.relu6, torch.sigmoid, F.sigmoid, torch.tanh, F.tanh, F.gelu, F.silu,
    F.elu, F.leaky_relu, F.softplus, F.hardtanh, F.hardswish, F.hardsigmoid, F.mish, F.selu, F.celu, F.logsigmoid,
    F.dropout, torch.dropout, torch.abs, torch.exp, torch.log, torch.log1p, torch.sqrt, torch.rsqrt, torch.neg,
    torch.square, torch.sin, torch.cos, torch.clamp, torch.clip, torch.sign, torch.floor, torch.ceil, torch.round,
    torch.erf, torch.pow, torch.sigmoid_, torch.tanh_, torch.clone, torch.detach, torch.nan_to_num, torch.threshold,
    F.threshold, torch.logical_not, torch.isnan, F.prelu, torch.addcmul, torch.lerp,
]
_INT_ARITH_FNS = [operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.pow,
                  operator.neg, operator.mod]   # also shape arithmetic on python ints -> _int_arith (keeps dyn_time)
_BINARY_FNS = [
    operator.and_, operator.or_, operator.xor, operator.lt, operator.le, operator.gt, operator.ge, operator.eq,
    operator.ne, operator.invert, operator.abs, torch.add, torch.sub, torch.mul, torch.div, torch.true_divide,
    torch.maximum, torch.minimum, torch.where, torch.fmod, torch.remainder, torch.atan2, torch.eq, torch.ne, torch.lt,
    torch.le, torch.gt, torch.ge, torch.logical_and, torch.logical_or, torch.rsub, torch.hypot, torch.complex, torch.polar,
]
_LAYOUT_FNS = [torch.transpose, torch.permute, torch.reshape, torch.unsqueeze, torch.squeeze, torch.flatten,
               torch.swapaxes, torch.swapdims, torch.movedim, torch.moveaxis, torch.t, torch.view_as_real,
               torch.view_as_complex, torch.real, torch.imag, torch.conj, torch.contiguous_format]
_UNARY_METHODS = ["relu", "sigmoid", "tanh", "abs", "exp", "log", "sqrt", "neg", "clamp", "clip", "float", "double",
                  "half", "int", "long", "bool", "to", "type", "type_as", "contiguous", "clone", "detach", "pow",
                  "square", "sin", "cos", "exp_", "relu_", "sigmoid_", "tanh_", "clamp_", "mul_", "add_", "sub_",
                  "div_", "fill_", "zero_", "neg_", "abs_", "sign", "floor", "ceil", "round", "log1p", "rsqrt",
                  "erf", "nan_to_num", "masked_fill", "lerp", "addcmul", "new_tensor"]
_BINARY_METHODS = ["add", "sub", "mul", "div", "true_divide", "rsub", "maximum", "minimum", "where", "eq", "ne",
                   "lt", "le", "gt", "ge", "fmod", "remainder", "__add__", "__sub__", "__mul__", "__truediv__",
                   "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "logical_and", "logical_or", "atan2"]
_LAYOUT_METHODS = ["transpose", "permute", "unsqueeze", "squeeze", "flatten", "t", "swapaxes", "swapdims",
                   "movedim", "moveaxis", "expand", "expand_as", "unflatten", "real", "imag", "conj", "view_as",
                   "reshape_as", "as_strided"]
_VIEW_METHODS = ["view", "reshape"]

_UNARY_MODULES = (nn.ReLU, nn.ReLU6, nn.GELU, nn.SiLU, nn.Tanh, nn.Sigmoid, nn.ELU, nn.LeakyReLU, nn.PReLU,
                  nn.Softplus, nn.Hardtanh, nn.Hardswish, nn.Hardsigmoid, nn.Mish, nn.SELU, nn.CELU, nn.LogSigmoid,
                  nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout, nn.Identity, nn.Threshold, nn.Tanhshrink,
                  nn.Softsign, nn.Hardshrink, nn.Softshrink)

_REDUCE_FNS = {
    torch.sum: 1, torch.mean: 1, torch.amax: 1, torch.amin: 1, torch.max: 1, torch.min: 1, torch.std: 1,
    torch.var: 1, torch.prod: 1, torch.cumsum: 1, torch.cumprod: 1, torch.logsumexp: 1, torch.argmax: 1,
    torch.argmin: 1, torch.softmax: 1, torch.log_softmax: 1, F.softmax: 1, F.log_softmax: 1, F.softmin: 1,
    F.glu: 1, torch.flip: 1, torch.roll: 2, F.normalize: 2, torch.norm: 2, torch.nn.functional.gumbel_softmax: 2,
    torch.any: 1, torch.all: 1, torch.median: 1, torch.var_mean: 1, torch.std_mean: 1, torch.diff: 2,
}
_REDUCE_METHODS = {
    "sum": 1, "mean": 1, "amax": 1, "amin": 1, "max": 1, "min": 1, "std": 1, "var": 1, "prod": 1, "cumsum": 1,
    "cumprod": 1, "logsumexp": 1, "argmax": 1, "argmin": 1, "softmax": 1, "log_softmax": 1, "flip": 1,
    "roll": 2, "norm": 2, "any": 1, "all": 1, "median": 1, "diff": 2,
}
_FORBIDDEN_FNS = {
    torch.einsum: "einsum is not supported in v1",
    torch.bmm: "bmm mixes batch/time; use matmul with time as a batch dim",
    F.scaled_dot_product_attention: "attention over the time axis is not streamable",
    F.multi_head_attention_forward: "attention over the time axis is not streamable",
    torch.split: "split/chunk/unbind are not supported in v1", torch.chunk: "split/chunk/unbind are not supported in v1",
    torch.unbind: "split/chunk/unbind are not supported in v1", torch.arange: "arange over a dynamic length",
    F.group_norm: "GroupNorm normalises over time", F.instance_norm: "InstanceNorm normalises over time",
    F.adaptive_avg_pool1d: "adaptive pooling is not streamable", F.adaptive_max_pool1d: "adaptive pooling is not streamable",
    F.adaptive_avg_pool2d: "adaptive pooling is not streamable", F.adaptive_max_pool2d: "adaptive pooling is not streamable",
    F.fold: "fold/unfold are not supported", F.unfold: "fold/unfold are not supported",
    torch.fft.fft: "fft over time is not streamable", torch.stft: "stft over time is not streamable",
    torch.istft: "istft is not streamable", torch.gather: "gather/scatter are not supported",
    torch.index_select: "index_select is not supported", torch.sort: "sort is not supported", torch.topk: "topk is not supported",
}
_FORBIDDEN_METHODS = {"split": "split/chunk/unbind are not supported in v1", "chunk": "split/chunk/unbind are not supported in v1",
                      "unbind": "split/chunk/unbind are not supported in v1", "unfold": "unfold is not supported",
                      "sort": "sort is not supported", "topk": "topk is not supported", "gather": "gather is not supported",
                      "index_select": "index_select is not supported", "repeat": "repeat is not supported",
                      "repeat_interleave": "repeat_interleave is not supported", "tile": "tile is not supported",
                      "item": "item() is not supported", "tolist": "tolist() is not supported", "numpy": "numpy() is not supported"}
_FORBIDDEN_MODULES = {
    nn.GroupNorm: "GroupNorm normalises over time", nn.InstanceNorm1d: "InstanceNorm normalises over time",
    nn.InstanceNorm2d: "InstanceNorm normalises over time", nn.LocalResponseNorm: "LocalResponseNorm not supported",
    nn.MultiheadAttention: "attention over the time axis is not streamable",
    nn.TransformerEncoderLayer: "attention over the time axis is not streamable",
    nn.TransformerEncoder: "attention over the time axis is not streamable",
    nn.AdaptiveAvgPool1d: "adaptive pooling is not streamable", nn.AdaptiveAvgPool2d: "adaptive pooling is not streamable",
    nn.AdaptiveMaxPool1d: "adaptive pooling is not streamable", nn.AdaptiveMaxPool2d: "adaptive pooling is not streamable",
    nn.Unfold: "unfold is not supported", nn.Fold: "fold is not supported",
    nn.ReflectionPad1d: "reflection pad", nn.ReflectionPad2d: "reflection pad",
    nn.ReplicationPad1d: "replication pad", nn.ReplicationPad2d: "replication pad",
    nn.CircularPad1d: "circular pad", nn.CircularPad2d: "circular pad",
    nn.PixelShuffle: "PixelShuffle not supported", nn.ChannelShuffle: "ChannelShuffle not supported",
    nn.Embedding: "Embedding not supported", nn.LSTMCell: "*Cell modules: use nn.LSTM/GRU/RNN",
    nn.GRUCell: "*Cell modules: use nn.LSTM/GRU/RNN", nn.RNNCell: "*Cell modules: use nn.LSTM/GRU/RNN",
}

FUNCTION_TABLE: dict = {}
METHOD_TABLE: dict = {}
MODULE_TABLE: list = []   # [(type, handler)] searched in order (subclass aware)

for f in _UNARY_FNS + _BINARY_FNS + _INT_ARITH_FNS:
    FUNCTION_TABLE[f] = _int_arith if f in _INT_ARITH_FNS else _elementwise
for f in _LAYOUT_FNS:
    FUNCTION_TABLE[f] = _layout
FUNCTION_TABLE[torch.reshape] = _view
FUNCTION_TABLE[torch.cat] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[torch.concat] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[torch.stack] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[operator.getitem] = _getitem
FUNCTION_TABLE[getattr] = _getattr
FUNCTION_TABLE[torch.matmul] = _matmul
FUNCTION_TABLE[operator.matmul] = _matmul
FUNCTION_TABLE[F.linear] = _linear
FUNCTION_TABLE[F.layer_norm] = _layernorm_fn
FUNCTION_TABLE[F.batch_norm] = _elementwise
FUNCTION_TABLE[F.pad] = _pad_fn
FUNCTION_TABLE[torch.conv1d] = _conv_fn(1)
FUNCTION_TABLE[torch.conv2d] = _conv_fn(2)
FUNCTION_TABLE[F.conv1d] = _conv_fn(1)
FUNCTION_TABLE[F.conv2d] = _conv_fn(2)
FUNCTION_TABLE[torch.conv_transpose1d] = _convt_fn(1)
FUNCTION_TABLE[torch.conv_transpose2d] = _convt_fn(2)
FUNCTION_TABLE[F.conv_transpose1d] = _convt_fn(1)
FUNCTION_TABLE[F.conv_transpose2d] = _convt_fn(2)
FUNCTION_TABLE[F.max_pool1d] = _pool_fn("max", 1)
FUNCTION_TABLE[F.max_pool2d] = _pool_fn("max", 2)
FUNCTION_TABLE[F.avg_pool1d] = _pool_fn("avg", 1)
FUNCTION_TABLE[F.avg_pool2d] = _pool_fn("avg", 2)
FUNCTION_TABLE[F.interpolate] = _interpolate_fn
FUNCTION_TABLE[F.upsample] = _interpolate_fn
for f, pos in _REDUCE_FNS.items():
    FUNCTION_TABLE[f] = _dim_op(pos)
for f, why in _FORBIDDEN_FNS.items():
    FUNCTION_TABLE[f] = _forbidden(why)

for m in _UNARY_METHODS + _BINARY_METHODS:
    METHOD_TABLE[m] = _elementwise
for m in _LAYOUT_METHODS:
    METHOD_TABLE[m] = _layout
for m in _VIEW_METHODS:
    METHOD_TABLE[m] = _view
METHOD_TABLE["size"] = _size
METHOD_TABLE["dim"] = lambda ctx: _const(ctx)
METHOD_TABLE["numel"] = lambda ctx: _const(ctx, dyn_time=ctx.in_time(ctx.node.args[0]) is not None)
METHOD_TABLE["matmul"] = _matmul
METHOD_TABLE["__matmul__"] = _matmul
METHOD_TABLE["__getitem__"] = _getitem
for m, pos in _REDUCE_METHODS.items():
    METHOD_TABLE[m] = _dim_op(pos)
for m, why in _FORBIDDEN_METHODS.items():
    METHOD_TABLE[m] = _forbidden(why)

MODULE_TABLE += [(t, _forbidden(why)) for t, why in _FORBIDDEN_MODULES.items()]
MODULE_TABLE += [
    (nn.Conv1d, _conv_module(1)), (nn.Conv2d, _conv_module(2)),
    (nn.ConvTranspose1d, _convt_module(1)), (nn.ConvTranspose2d, _convt_module(2)),
    (nn.MaxPool1d, _pool_module("max", 1)), (nn.MaxPool2d, _pool_module("max", 2)),
    (nn.AvgPool1d, _pool_module("avg", 1)), (nn.AvgPool2d, _pool_module("avg", 2)),
    (nn.ConstantPad1d, _pad_module), (nn.ConstantPad2d, _pad_module), (nn.ZeroPad1d, _pad_module), (nn.ZeroPad2d, _pad_module),
    (nn.Upsample, _upsample_module),
    (nn.RNNBase, _rnn_module),
    (nn.Linear, _linear), (nn.Bilinear, _forbidden("Bilinear not supported")),
    (nn.modules.batchnorm._BatchNorm, _batchnorm),
    (nn.LayerNorm, _layernorm_module), (nn.Softmax, _softmax_module), (nn.LogSoftmax, _softmax_module),
    (nn.Flatten, _flatten_module), (nn.Unflatten, _flatten_module), (nn.GLU, _glu_module),
    (_UNARY_MODULES, _elementwise),
]


def register_pointwise(target) -> None:
    """Escape hatch: declare a function / method name / module type as pointwise along time."""
    if isinstance(target, str):
        METHOD_TABLE[target] = _elementwise
    elif isinstance(target, type) and issubclass(target, nn.Module):
        MODULE_TABLE.insert(0, (target, _elementwise))
    else:
        FUNCTION_TABLE[target] = _elementwise


def register_handler(target, handler) -> None:
    if isinstance(target, str):
        METHOD_TABLE[target] = handler
    elif isinstance(target, type) and issubclass(target, nn.Module):
        MODULE_TABLE.insert(0, (target, handler))
    else:
        FUNCTION_TABLE[target] = handler


def _lookup_module(m: nn.Module):
    for typ, h in MODULE_TABLE:
        if isinstance(m, typ):
            return h
    return None


def extract(ctx: NodeCtx) -> TemporalSpec:
    n = ctx.node
    if n.op == "placeholder":
        t = ctx.runs.time_dim
        if t is None:
            return _const(ctx)
        return TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"placeholder": True})
    if n.op == "get_attr":
        return _const(ctx)
    if n.op == "output":
        return _output(ctx)
    if n.op == "call_module":
        m = ctx.module
        h = _lookup_module(m)
        if h is None:
            # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
            raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_function":
        h = FUNCTION_TABLE.get(n.target)
        if h is None:
            raise ctx.err(f"unknown function {getattr(n.target, '__name__', n.target)}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = METHOD_TABLE.get(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
