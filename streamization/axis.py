"""Time-axis tracking and graph classification.

Strategy: run ShapeProp three times — at sequence length L, at 2L, and at batch B+1 —
and for every node take the unique dim whose size changes with L as its time axis
(and the one that changes with B as its batch axis). Per-op handlers (the registry package)
then validate that the op is really streamable and extract its window parameters.
"""
from __future__ import annotations

import math
import operator
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.fx as fx
from torch.fx.node import map_aggregate
from torch.fx.passes.shape_prop import ShapeProp, TensorMetadata, _extract_tensor_metadata

from . import registry
from .errors import AxisTrackingError, UnsupportedOpError
from .registry.handlers.recurrent import framewise_zero_h0
from .temporal import Kind, NodeInfo, TemporalSpec


class _Prop(ShapeProp):
    """ShapeProp that names the failing node in a streamization error (without printing tracebacks)."""

    def __init__(self, gm, what: str):
        super().__init__(gm)
        self.what = what

    def run_node(self, n):
        try:
            result = fx.Interpreter.run_node(self, n)
        except (UnsupportedOpError, AxisTrackingError):
            raise
        except Exception as e:
            msg = str(e).split("\n")[0]
            raise AxisTrackingError(n.name, f"fails when the {self.what} ({type(e).__name__}: {msg})") from e
        found = False

        def extract(obj):
            nonlocal found
            if isinstance(obj, torch.Tensor):
                found = True
                return _extract_tensor_metadata(obj)
            return obj

        meta = map_aggregate(result, extract)
        if found:
            n.meta["tensor_meta"] = meta
        n.meta["type"] = type(result)
        return result


def _shape_tree(meta):
    if isinstance(meta, TensorMetadata):
        return tuple(meta.shape)
    if isinstance(meta, (tuple, list)):
        return tuple(_shape_tree(m) for m in meta)
    return None


def _dtype_tree(meta):
    if isinstance(meta, TensorMetadata):
        return meta.dtype
    if isinstance(meta, (tuple, list)):
        return tuple(_dtype_tree(m) for m in meta)
    return None


def _is_shape(s) -> bool:
    return isinstance(s, tuple) and all(isinstance(d, int) for d in s)


@dataclass
class ShapeRuns:
    base: Any          # shape tree at length L
    longer: Any        # shape tree at the longer length (2L, or L + d from length_step / the search)
    batch: Any         # shape tree at batch B + 1 (None if not run)
    dtype: Any
    time_dim: Any      # inferred (tree for tuple outputs)
    batch_dim: Any
    error: Any = None  # deferred AxisTrackingError from the inference (raised after the op handler ran)


def _varying_dim(s0, s1, name: str, what: str) -> Optional[int]:
    if not (_is_shape(s0) and _is_shape(s1)):
        return None
    if len(s0) != len(s1):
        raise AxisTrackingError(name, f"rank changes with the {what} length")
    diff = [i for i, (a, b) in enumerate(zip(s0, s1)) if a != b]
    if not diff:
        return None
    if len(diff) > 1:
        raise AxisTrackingError(name, f"more than one dim ({diff}) varies with the {what} length: time axis is entangled")
    return diff[0]


def _infer_tree(s0, s1, name, what):
    if isinstance(s0, tuple) and s0 and isinstance(s0[0], tuple):
        return tuple(_infer_tree(a, b, name, what) for a, b in zip(s0, s1))
    return _varying_dim(s0, s1, name, what)


def _extend(x: torch.Tensor, dim: int, n: int) -> torch.Tensor:
    return torch.cat([x] + [x.narrow(dim, 0, 1)] * n, dim)


def _candidate_steps(limit: int = 8192) -> list:
    """Smooth numbers 2^a 3^b 5^c <= limit: plausible periods of models that only accept some lengths."""
    out = set()
    a = 1
    while a <= limit:
        b = a
        while b <= limit:
            c = b
            while c <= limit:
                out.add(c)
                c *= 5
            b *= 3
        a *= 2
    return sorted(out)


def _propagate_all(gm, args, x, t, b, collect, length_step=None):
    with torch.no_grad():
        _Prop(gm, "example input is run").propagate(*args)
        r0 = collect()
        L = x.shape[t]
        # second run at another length: 2L keeps divisibility; models that only accept lengths of the form
        # L0 + k*P (e.g. valid convs + skip connections) need a step that is a multiple of P
        steps = [length_step] if length_step else [L] + [d for d in _candidate_steps() if d != L]
        first_err = None
        for d in steps:
            try:
                _Prop(gm, "sequence length changes").propagate(_extend(x, t, d), *args[1:])
                break
            except AxisTrackingError as e:
                first_err = first_err or e
        else:
            raise first_err
        if length_step is None and d != L:
            warnings.warn(f"the model only runs for some sequence lengths; used L+{d} for the time-axis analysis "
                          f"(pass length_step={d} to streamize() to skip the search)")
        r1 = collect()
        r2 = None
        if b is not None:
            try:
                _Prop(gm, "batch size changes").propagate(_extend(x, b, 1), *args[1:])
                r2 = collect()
            except AxisTrackingError as e:  # model hard-codes the batch size (or the input is unbatched)
                warnings.warn(f"batch axis tracking disabled: node '{e.node}' {e.reason}; pass batch_dim=None to silence")
                r2 = None
        _Prop(gm, "example input is run").propagate(*args)   # leave meta at the base shape
    return r0, r1, r2


def run_shape_props(gm: fx.GraphModule, example_input, time_dim: int = -1, batch_dim: Optional[int] = 0,
                    length_step: Optional[int] = None) -> dict:
    args = example_input if isinstance(example_input, (tuple, list)) else (example_input,)
    x = args[0]
    if not isinstance(x, torch.Tensor):
        raise ValueError("the first example input must be the time-bearing tensor")
    t = time_dim + x.dim() if time_dim < 0 else time_dim
    b = None if batch_dim is None else (batch_dim + x.dim() if batch_dim < 0 else batch_dim)
    if b == t:
        b = None

    def collect():
        out = {}
        for n in gm.graph.nodes:
            out[n.name] = (_shape_tree(n.meta.get("tensor_meta")), _dtype_tree(n.meta.get("tensor_meta")))
        return out

    try:
        r0, r1, r2 = _propagate_all(gm, args, x, t, b, collect, length_step)
    except AxisTrackingError as e:       # drop the Interpreter's "While executing ..." noise
        raise AxisTrackingError(e.node, e.reason) from None

    runs = {}
    for n in gm.graph.nodes:
        s0, d0 = r0[n.name]
        s1, _ = r1[n.name]
        s2 = r2[n.name][0] if r2 is not None else None
        if n.op == "output":
            runs[n.name] = ShapeRuns(s0, s1, s2, d0, None, None)
            continue
        err = None
        try:
            tdim = _infer_tree(s0, s1, n.name, "sequence")
        except AxisTrackingError as e:
            tdim, err = None, e
        bdim = None
        if s2 is not None:
            try:
                bdim = _infer_tree(s0, s2, n.name, "batch")
            except AxisTrackingError:
                bdim = None
        runs[n.name] = ShapeRuns(s0, s1, s2, d0, tdim, bdim, err)
    return runs


# --------------------------------------------------------------------------------------
# consistency checks
# --------------------------------------------------------------------------------------


def _expected_out_len(spec: TemporalSpec, L: int) -> Optional[int]:
    k = spec.kind
    if k in (Kind.POINTWISE, Kind.LAYOUT, Kind.RNN, Kind.SCAN, Kind.SYNC):
        return L
    if k is Kind.WINDOW:
        return (L + spec.pl + spec.pr - spec.k_eff) // spec.s + 1
    if k is Kind.CONVT:
        return (L - 1) * spec.s - 2 * spec.p + spec.k_eff + spec.op
    if k is Kind.UPSAMPLE:
        return L * spec.f
    if k in (Kind.CROP_HEAD, Kind.CROP_TAIL):
        return L - spec.crop
    return None


def _check(spec: TemporalSpec, ctx: registry.NodeCtx) -> None:
    if spec.kind is Kind.CONST:
        if spec.extra.get("zero_h0"):
            return
        if ctx.runs.time_dim is not None and not isinstance(ctx.runs.time_dim, tuple):
            raise AxisTrackingError(ctx.name, "output varies with the sequence length but the op has no time-bearing input")
        return
    if spec.extra.get("output"):
        return
    if spec.extra.get("outputs") is not None:
        return
    if spec.out_time_dim is None:
        raise AxisTrackingError(ctx.name, "time axis lost")
    if spec.extra.get("placeholder") or spec.extra.get("fold"):
        return          # a fold / unfold changes the length of the time-bearing dim by the batch size
    # find the reference input length
    ref = None
    for a in ctx.arg_nodes():
        try:
            ta = ctx.in_time(a)
        except UnsupportedOpError:
            continue
        if ta == spec.time_dim and ctx.in_shape(a) is not None:
            ref = a
            break
    if ref is None:
        return
    for run in ("base", "longer"):
        Lin = ctx.in_shape(ref, run)[spec.time_dim]
        Lout = getattr(ctx.runs, run)[spec.out_time_dim]
        exp = _expected_out_len(spec, Lin)
        if exp is not None and exp != Lout:
            raise AxisTrackingError(ctx.name, f"time length {Lin} -> {Lout} does not match the {spec.kind.value} rule (expected {exp})")


_DYN_OK_METHODS = {"view", "reshape", "expand", "new_zeros", "new_ones", "new_full", "new_empty", "size"}
_DYN_OK_FUNCTIONS = {torch.reshape} | {
    getattr(packet, o)                       # the same ops as they appear in a torch.export graph
    for packet in (torch.ops.aten.view, torch.ops.aten.reshape, torch.ops.aten._unsafe_view, torch.ops.aten.expand,
                   torch.ops.aten.new_zeros, torch.ops.aten.new_ones, torch.ops.aten.new_full,
                   torch.ops.aten.new_empty)
    for o in packet.overloads()
}
_DYN_OK_INT_FNS = ("getitem", "add", "sub", "mul", "floordiv", "truediv", "neg", "mod", "pow", "max", "min",
                   "sym_max", "sym_min")


def _propagate_fold(spec: TemporalSpec, ctx: registry.NodeCtx) -> None:
    """Keep a region whose time axis is folded into the batch dim frame-wise (see handlers/shape.py `_fold_spec`).

    Inside the region the time-bearing dim holds (b, t) or (t, b) rows, so the only ops that stream are those
    that treat it as a batch: pointwise and layout ops (their own handlers have already rejected a reduction or
    a softmax over it, as over time), and RNNs whose batch it is (handlers/recurrent.py). A window, an RNN over
    it, a resampling or a crop would run along rows that are not consecutive frames; a delay line (SYNC) cannot
    be kept in folded order either (analysis.py). A handler that decides the question itself -- the fold
    and unfold reshapes, the frame-wise RNN -- sets extra["folded"]; the row order (extra["fold_major"]) is
    carried along so that the unfold can check it restores the same one.
    """
    folded = [a for a in ctx.arg_nodes()
              if ctx.info(a) is not None and ctx.info(a).spec is not None and ctx.info(a).spec.extra.get("folded")]
    if not folded or spec.kind is Kind.CONST:
        return
    majors = {ctx.info(a).spec.extra.get("fold_major", "batch") for a in folded}
    if len(majors) > 1:
        raise UnsupportedOpError(ctx.name, f"mixes '{folded[0].name}' and '{folded[-1].name}', whose time axes are "
                                           "folded into the batch dim in different orders (batch- and time-major)")
    if "folded" in spec.extra:
        if spec.extra["folded"]:
            spec.extra.setdefault("fold_major", majors.pop())
        return
    if spec.extra.get("output"):
        raise UnsupportedOpError(ctx.name, f"returns '{folded[0].name}', whose time axis is folded into the batch dim; "
                                           "reshape it back to (batch, time, ...) first")
    if spec.kind not in (Kind.POINTWISE, Kind.LAYOUT, Kind.SYNC):
        raise UnsupportedOpError(ctx.name, f"{spec.kind.value} op along '{folded[0].name}', whose time axis is folded "
                                           "into the batch dim (only frame-wise ops may run until it is unfolded)")
    names = {a.name for a in folded}
    for a in ctx.arg_nodes():
        ia = ctx.info(a)
        if ia is not None and ia.spec is not None and ia.spec.out_time_dim is not None and a.name not in names:
            raise UnsupportedOpError(ctx.name, f"mixes '{a.name}' with '{folded[0].name}', whose time axis is folded "
                                               "into the batch dim")
    t_out, b_out = ctx.runs.time_dim, ctx.runs.batch_dim
    if b_out is not None and b_out != t_out:
        raise UnsupportedOpError(ctx.name, f"unfolds '{folded[0].name}' (time folded into the batch dim) with an op "
                                           "other than view / reshape / flatten")
    spec.extra["folded"] = True
    spec.extra["fold_major"] = majors.pop()


# --------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------


def classify_graph(gm: fx.GraphModule, example_input, time_dim: int = -1, batch_dim: Optional[int] = 0,
                   length_step: Optional[int] = None) -> dict:
    """Return {node_name: NodeInfo} with a TemporalSpec for every node, in topological order."""
    runs = run_shape_props(gm, example_input, time_dim, batch_dim, length_step)
    infos: dict = {}
    for node in gm.graph.nodes:
        ctx = registry.NodeCtx(node, gm, infos, runs[node.name])
        # dynamic-length ints may only feed view/reshape/expand
        zero_h0 = framewise_zero_h0(node)
        dyn_err = None          # a slice to a tensor's length may use it; its handler decides (helpers.length_slice_spec)
        is_slice = node.op == "call_function" and (node.target is operator.getitem or
                                                    getattr(node.target, "__name__", "").startswith("slice"))
        for a in node.all_input_nodes:
            ia = infos[a.name]
            if ia.spec is not None and ia.spec.extra.get("dyn_time"):
                is_int_result = runs[node.name].base is None
                ok = (node.op == "call_method" and node.target in _DYN_OK_METHODS) or \
                     (node.op == "call_function" and (node.target in _DYN_OK_FUNCTIONS or
                      (is_int_result and getattr(node.target, "__name__", "") in _DYN_OK_INT_FNS))) or \
                     node.op == "output" or zero_h0
                if not ok:
                    dyn_err = dyn_err or UnsupportedOpError(node.name, f"uses the dynamic time length from '{a.name}' (only view/reshape/expand may)")
                    if not is_slice:
                        raise dyn_err
            is_tuple_select = node.op == "call_function" and node.target is operator.getitem and ia.spec is not None \
                and ia.spec.extra.get("outputs") is not None
            if ia.spec is not None and ia.spec.extra.get("final_state") and node.op != "output" and not is_tuple_select:
                raise UnsupportedOpError(node.name, f"consumes the final RNN state '{a.name}' (only the graph output may)")
        try:
            spec = registry.extract(ctx)
        except AxisTrackingError:
            if runs[node.name].error is not None:
                raise runs[node.name].error from None
            raise
        if runs[node.name].error is not None:
            raise runs[node.name].error from None
        if dyn_err is not None and not spec.extra.get("length_of"):
            raise dyn_err
        _propagate_fold(spec, ctx)
        if zero_h0 and spec.kind is Kind.CONST:
            spec.extra["zero_h0"] = True        # sized by the chunk: rebuilt from the live length in every call
        spec.extra["runs"] = runs[node.name]
        _check(spec, ctx)
        shape = runs[node.name].base
        info = NodeInfo(name=node.name, op=node.op, target=str(node.target), time_dim=spec.time_dim,
                        shape=shape, dtype=runs[node.name].dtype, spec=spec, batch_dim=runs[node.name].batch_dim)
        infos[node.name] = info
    return infos
