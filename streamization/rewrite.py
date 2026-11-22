"""Graph rewrites that make a model easier to stream and to lower.

`maxpool1d_as_2d` works around torch.export: every max_pool1d form specialises the time
length (torch 2.13), while max_pool2d keeps it dynamic, so a 1d max-pool is re-expressed
as the identical 2d one over a unit height.

`subpixel_convtranspose` replaces every transposed conv by the equal sub-pixel (polyphase)
form:  conv (s * Cout channels) -> interleave the s phases along each spatial axis -> crop.

Why: a streamed transposed conv overlap-adds each call's output into a float tail, so the
frames at a chunk boundary are sums of two calls -- no quantized kernel computes that. The
sub-pixel form has no overlap-add: its state is an ordinary input FIFO (integer state
applies), its conv is an ordinary conv (a backend fuses `dequantize -> conv -> quantize`),
and the interleave / crops only move frames (`registry/handlers/shape.py:time_merge_factor`).

The derivation, per spatial axis with stride s, dilation d, kernel k, padding p and
output_padding op: output frame o' = o + p of the uncropped output is i*s + m*d for input
frame i and tap m. With o' = t*s + r, tap m lands on phase r = (m*d) mod s from input
t - (m*d) // s. So phase r is a causal conv over the input with the taps of that phase at
offsets 0..Q, Q = d(k-1) // s. Symmetric padding R = ceil((d(k-1) + 1 + op) / s) - 1 >= Q
keeps the conv a plain padded conv; the R - Q extra frames on the left and the surplus on
the right are cropped: head p + (R - Q)s, tail s(R + 1) + p - d(k-1) - 1 - op, both constant.
"""
from __future__ import annotations

import itertools
import math
import operator
import warnings
from typing import Optional

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import Node

from .tracing import symbolic_trace

_CONV = {1: F.conv1d, 2: F.conv2d}
_FN_TARGETS = {F.conv_transpose1d: 1, F.conv_transpose2d: 2, torch.conv_transpose1d: 1, torch.conv_transpose2d: 2}
for _name, _nd in (("conv_transpose1d", 1), ("conv_transpose2d", 2)):
    _packet = getattr(torch.ops.aten, _name, None)
    if _packet is not None:
        for _o in _packet.overloads():
            _FN_TARGETS[getattr(_packet, _o)] = _nd


def _tup(v, nd: int) -> tuple:
    v = tuple(v) if isinstance(v, (tuple, list)) else (v,) * nd
    return v * nd if len(v) == 1 and nd > 1 else v


def subpixel_weights(weight: torch.Tensor, bias: Optional[torch.Tensor], stride, dilation, groups: int,
                     fill: Optional[torch.Tensor] = None):
    """The sub-pixel conv's (weight, bias, Q per axis) for a transposed conv's weight (Cin, Cout/g, k...).

    The taps no phase uses are 0; for an integer weight pass `fill`, the zero point per
    output channel of the transposed conv (shape (Cout/g,) or a scalar), which is what an
    integer weight must hold to dequantize to 0.
    """
    nd = weight.dim() - 2
    Cin, Cg, *ks = weight.shape
    g = groups
    Cin_g = Cin // g
    s, d = _tup(stride, nd), _tup(dilation, nd)
    Q = [d[a] * (ks[a] - 1) // s[a] for a in range(nd)]
    P = math.prod(s)
    W = weight.new_zeros((g * P * Cg, Cin_g, *[q + 1 for q in Q]))
    if fill is not None:
        rows = torch.as_tensor(fill, dtype=weight.dtype).reshape(-1)
        rows = rows.repeat(g * P) if rows.numel() == Cg else rows.expand(g * P * Cg)
        W += rows.view(-1, *[1] * (W.dim() - 1))
    for taps in itertools.product(*[range(k) for k in ks]):
        phase, pos = 0, []
        for a in range(nd):
            off = taps[a] * d[a]
            phase = phase * s[a] + off % s[a]
            pos.append(Q[a] - off // s[a])
        for gi in range(g):
            rows = slice((gi * P + phase) * Cg, (gi * P + phase + 1) * Cg)
            W[(rows, slice(None), *pos)] = weight[(slice(gi * Cin_g, (gi + 1) * Cin_g), slice(None), *taps)].t()
    b = None
    if bias is not None:
        b = bias.view(g, 1, Cg).expand(g, P, Cg).reshape(-1).clone()
    return W, b, Q


def _is_dequantized_constant(v) -> bool:
    return isinstance(v, Node) and v.op == "call_function" and v.target in _DQ_PER_TENSOR + _DQ_PER_CHANNEL and \
        isinstance(v.args[0], Node) and v.args[0].op == "get_attr"


def _conv_transpose_args(gm: fx.GraphModule, n: Node, only_quantized: bool = False) -> Optional[dict]:
    """The transposed conv's parameters, or None (with a warning) when it cannot be rewritten.

    `only_quantized`: consider only a transposed conv whose weight is a dequantized integer
    constant (a convert_pt2e graph), and skip every other one silently.
    """
    if only_quantized:
        if n.op != "call_function" or n.target not in _FN_TARGETS:
            return None
        w = n.args[1] if len(n.args) > 1 else n.kwargs.get("weight")
        if not _is_dequantized_constant(w):
            return None
    if n.op == "call_module":
        m = gm.get_submodule(n.target)
        if not isinstance(m, (nn.ConvTranspose1d, nn.ConvTranspose2d)):
            return None
        if len(n.args) > 1 or n.kwargs.get("output_size") is not None:
            warnings.warn(f"{n.name}: ConvTranspose with output_size is left as it is")
            return None
        if m.padding_mode != "zeros":
            return None
        nd = 1 if isinstance(m, nn.ConvTranspose1d) else 2
        return dict(nd=nd, x=n.args[0], weight=m.weight, bias=m.bias, wq=None, bq=None, stride=m.stride,
                    padding=m.padding, output_padding=m.output_padding, groups=m.groups, dilation=m.dilation,
                    prefix=n.target)
    if n.op == "call_function" and n.target in _FN_TARGETS:
        nd = _FN_TARGETS[n.target]
        names = ["input", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]
        b = dict(bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
        b.update({k: v for k, v in zip(names, n.args)})
        b.update({k: v for k, v in n.kwargs.items() if k in names})

        try:
            weight, wq = _const_or_dequantized(gm, b["weight"], n.name, "weight", out_axis=1)
            bias, bq = _const_or_dequantized(gm, b["bias"], n.name, "bias", out_axis=0)
        except LookupError as e:
            warnings.warn(f"{n.name}: transposed conv left as it is ({e})")
            return None
        return dict(nd=nd, x=b["input"], weight=weight, bias=bias, wq=wq, bq=bq, stride=b["stride"],
                    padding=b["padding"], output_padding=b["output_padding"], groups=b["groups"],
                    dilation=b["dilation"], prefix=n.name)
    return None


try:
    import torch.ao.quantization.fx._decomposed  # noqa: F401  registers torch.ops.quantized_decomposed
    _QD = torch.ops.quantized_decomposed
    # the overloads, and the packet itself (what a symbolically traced `qd.dequantize_per_channel(...)` calls)
    _all = lambda p: tuple(getattr(p, o) for o in p.overloads()) + (p,)
    _DQ_PER_TENSOR = _all(_QD.dequantize_per_tensor)
    _DQ_PER_CHANNEL = _all(_QD.dequantize_per_channel)
    _Q_PER_TENSOR = _all(_QD.quantize_per_tensor)
except Exception:                                 # pragma: no cover - torch without quantized_decomposed
    _DQ_PER_TENSOR = _DQ_PER_CHANNEL = _Q_PER_TENSOR = ()


def _attr_value(gm: fx.GraphModule, v: Node):
    obj = gm
    for part in v.target.split("."):
        obj = getattr(obj, part)
    return obj


def _const_or_dequantized(gm: fx.GraphModule, v, name: str, what: str, out_axis: int):
    """(tensor, quant) for a weight / bias argument.

    A get_attr gives its tensor and quant None. A `dequantize(get_attr int tensor, ...)` --
    what convert_pt2e leaves -- gives the integer tensor and a dict describing the
    dequantize: its node, whether it is per channel, and its constant qparams. A per-channel
    dequantize must run along the output-channel axis (`out_axis`), since that is the axis
    the sub-pixel conv multiplies by the number of phases.
    """
    if v is None or not isinstance(v, Node):
        return v, None
    if v.op == "get_attr":
        return _attr_value(gm, v), None
    if v.op == "call_function" and v.target in _DQ_PER_TENSOR + _DQ_PER_CHANNEL and \
            isinstance(v.args[0], Node) and v.args[0].op == "get_attr":
        t = _attr_value(gm, v.args[0])
        if t.is_floating_point():
            raise LookupError(f"the {what}'s dequantize reads a float tensor")
        per_channel = v.target in _DQ_PER_CHANNEL
        if per_channel:
            if v.args[3] % t.dim() != out_axis:
                raise LookupError(f"per-channel {what} quantization along axis {v.args[3]}, not the output channels")
            for a in v.args[1:3]:
                if isinstance(a, Node) and a.op != "get_attr":
                    raise LookupError(f"the {what}'s qparams are computed")
            scales = _attr_value(gm, v.args[1])
            zps = _attr_value(gm, v.args[2]) if isinstance(v.args[2], Node) else v.args[2]
            return t, dict(node=v, per_channel=True, scales=scales, zps=zps)
        zp = v.args[2]
        zp = _attr_value(gm, zp) if isinstance(zp, Node) and zp.op == "get_attr" else zp
        if isinstance(zp, Node):
            raise LookupError(f"the {what}'s zero point is computed")
        return t, dict(node=v, per_channel=False, zps=zp)
    raise LookupError(f"the {what} is computed, not a constant")


def _attr(gm: fx.GraphModule, new: dict, name: str, value: torch.Tensor) -> str:
    """A fresh top-level attribute name for `value`, recorded in `new`."""
    name = name.replace(".", "_")
    base, i = name, 0
    while hasattr(gm, name) or name in new:
        i += 1
        name = f"{base}_{i}"
    value = value.detach().clone()
    new[name] = nn.Parameter(value, requires_grad=value.requires_grad) if value.is_floating_point() else value
    return name


class SubpixelCostWarning(UserWarning):
    """The sub-pixel form of a transposed conv does more multiply-adds than the transposed conv itself."""


def _warn_cost(name: str, ks, s, d, Q) -> None:
    """Warn when some phase gets fewer taps than another: a dense conv pads it with zero taps.

    A transposed conv does k multiply-adds per input frame (per channel pair); the sub-pixel
    conv does s * (Q + 1), one kernel of the longest phase for every phase. They are equal
    exactly when every phase receives the same number of taps: k a multiple of s with a
    dilation coprime to s.
    """
    reasons, dense, sparse = [], 1, 1
    for ax, (k, st, dl, q) in enumerate(zip(ks, s, d, Q)):
        taps = [0] * st
        for m in range(k):
            taps[(m * dl) % st] += 1
        dense *= st * (q + 1)
        sparse *= k
        if st * (q + 1) == k:
            continue
        where = f" along spatial axis {ax}" if len(ks) > 1 else ""
        empty = [r for r, c in enumerate(taps) if c == 0]
        if empty:
            reasons.append(f"{where.strip() + ': ' if where else ''}phase(s) {empty} of {st} receive no tap at all, "
                           f"because dilation {dl} and stride {st} share a factor -- their output frames are bias only, "
                           f"yet the conv computes them (taps per phase {taps})")
        else:
            reasons.append(f"{where.strip() + ': ' if where else ''}kernel {k} is not a multiple of stride {st}, "
                           f"so the phases get unequal numbers of taps {taps} and one conv pads the shorter "
                           f"phases with zero taps up to {q + 1}")
    if dense == sparse:
        return
    warnings.warn(
        f"{name}: the sub-pixel form of this transposed conv does {100 * (dense - sparse) / sparse:.0f}% more "
        f"multiply-adds ({dense} instead of {sparse} taps per input frame and channel pair), and its weight is "
        f"larger by the same factor (the extra entries are zeros). Cause: " + "; ".join(reasons) + ". "
        f"The output is still exact. A kernel size that is a multiple of the stride (and a dilation coprime to "
        f"it) costs nothing extra -- it is also the usual advice against checkerboard artifacts.",
        SubpixelCostWarning, stacklevel=4)


def _per_phase(t, g: int, P: int, Cg: int):
    """A per-output-channel tensor of the transposed conv (Cg or g*Cg entries) for the g*P*Cg sub-pixel channels."""
    t = torch.as_tensor(t).reshape(-1)
    if t.numel() == Cg:                           # shared by the groups
        return t.repeat(g * P)
    return t.view(g, 1, Cg).expand(g, P, Cg).reshape(-1).clone()


def _dequantized(gm, new, g: fx.Graph, env: dict, q: dict, data: torch.Tensor, tag: str, grow) -> Node:
    """Re-emit a dequantize on a rearranged integer tensor; per-channel qparams follow the channels (`grow`)."""
    dq = q["node"]
    args = list(dq.args)
    args[0] = g.get_attr(_attr(gm, new, f"{tag}_int", data))
    if q["per_channel"]:
        args[1] = g.get_attr(_attr(gm, new, f"{tag}_scales", grow(q["scales"])))
        if isinstance(q["zps"], torch.Tensor):
            args[2] = g.get_attr(_attr(gm, new, f"{tag}_zero_points", grow(q["zps"])))
        args[3] = 0                               # the sub-pixel weight's output channels are dim 0
    old = lambda v: v if v.graph is g else env[v]  # map only the original graph's nodes
    args = [fx.node.map_arg(x, old) for x in args]
    new_dq = g.create_node("call_function", dq.target, tuple(args), fx.node.map_arg(dict(dq.kwargs), old))
    new_dq.meta = dict(dq.meta)
    return new_dq


# elementwise single-input ops that commute with the interleave and the crops (they only move frames)
_ELEMENTWISE = {torch.relu, F.relu, F.relu6, F.hardtanh, torch.clamp, torch.ops.aten.relu.default,
                torch.ops.aten.relu6.default if hasattr(torch.ops.aten, "relu6") else torch.relu,
                torch.ops.aten.hardtanh.default, torch.ops.aten.clamp.default}


def _sinkable_chain(n: Node, env: dict) -> list:
    """The ops after `n` that can run before the interleave: single-user elementwise ops, up to and
    including a per-tensor quantize. Moving them keeps `dequantize -> conv [-> relu] -> quantize`
    adjacent, which is the pattern a backend fuses, and lets the frames be moved as int8."""
    chain, cur = [], n
    while len(cur.users) == 1:
        u = next(iter(cur.users))
        is_q = u.op == "call_function" and u.target in _Q_PER_TENSOR
        is_elem = (u.op == "call_function" and u.target in _ELEMENTWISE) or \
                  (u.op == "call_method" and u.target in ("relu", "clamp"))
        if not (is_q or is_elem) or u.args[0] is not cur:
            break
        if any(isinstance(a, Node) and a is not cur and a not in env for a in u.all_input_nodes):
            break                                 # an input defined later: stop here
        chain.append(u)
        cur = u
        if is_q:
            break
    return chain


def _sources(gm: fx.GraphModule, n: Node, a: dict) -> list:
    """The model's tensors that the sub-pixel form of `n` copied values from."""
    if n.op == "call_module":                     # its tensors, not `m.weight`: a parametrization computes that
        m = gm.get_submodule(n.target)
        return [*m.parameters(), *m.buffers()]
    quant = [q[k] for q in (a["wq"], a["bq"]) if q is not None for k in ("scales", "zps") if k in q]
    return [t for t in (a["weight"], a["bias"], *quant) if isinstance(t, torch.Tensor)]


def _emit(gm: fx.GraphModule, new: dict, g: fx.Graph, n: Node, a: dict, env: dict) -> tuple:
    """Emit the sub-pixel form of transposed conv `n`. Returns (value, the original nodes it replaces)."""
    nd = a["nd"]
    s, d = _tup(a["stride"], nd), _tup(a["dilation"], nd)
    p, op = _tup(a["padding"], nd), _tup(a["output_padding"], nd)
    ks = a["weight"].shape[2:]
    groups = a["groups"]
    Cg = a["weight"].shape[1]
    P = math.prod(s)
    wq, bq = a["wq"], a["bq"]
    fill = None if wq is None else wq["zps"]
    W, bias, Q = subpixel_weights(a["weight"], a["bias"], s, d, groups, fill=fill)
    _warn_cost(f"transposed conv '{a['prefix']}'", ks, s, d, Q)
    R = [math.ceil((d[i] * (ks[i] - 1) + 1 + op[i]) / s[i]) - 1 for i in range(nd)]
    grow = lambda t: _per_phase(t, groups, P, Cg)
    if wq is None:
        w_node = g.get_attr(_attr(gm, new, f"{a['prefix']}_subpixel_weight", W))
    else:                                         # convert_pt2e graph: the same integers, rearranged
        w_node = _dequantized(gm, new, g, env, wq, W, f"{a['prefix']}_subpixel_weight", grow)
    if bias is None:
        b_node = None
    elif bq is None:
        b_node = g.get_attr(_attr(gm, new, f"{a['prefix']}_subpixel_bias", bias))
    else:
        b_node = _dequantized(gm, new, g, env, bq, bias, f"{a['prefix']}_subpixel_bias", grow)
    y = g.call_function(_CONV[nd], (a["x"], w_node, b_node, 1, tuple(R), 1, groups))
    chain = _sinkable_chain(n, env)
    prev = n
    for u in chain:                               # relu / quantize before the interleave
        y = g.node_copy(u, lambda v, y=y, prev=prev: y if v is prev else env[v])
        prev = u
    # interleave: (B, g, s..., Cg, T...) -> (B, g, Cg, T1, s1, T2, s2 ...) -> (B, Cout, T1*s1, ...)
    # One axis at a time, last first: the channels are [g][r_1]..[r_nd][Cg], so interleaving
    # axis a is view (B, g*prod(s[:a]), s[a], Cg, *spatial) -> move the phase behind spatial
    # axis a -> merge the two. Rank 4 + nd at most: XNNPACK takes no more than 6 dims.
    B = g.call_method("size", (y, 0))
    for ax in reversed(range(nd)):
        lead = groups * math.prod(s[:ax])
        T = [g.call_method("size", (y, 2 + i)) for i in range(nd)]
        y = g.call_method("view", (y, B, lead, s[ax], Cg, *T))
        order = [0, 1, 3] + [4 + i for i in range(nd)]
        order.insert(4 + ax, 2)                   # the phase right after spatial axis `ax`
        y = g.call_method("permute", (y, *order))
        T[ax] = g.call_function(operator.mul, (T[ax], s[ax]))
        y = g.call_method("reshape", (y, B, lead * Cg, *T))
    # crops, one slice per end so a time axis becomes a CROP_HEAD and a CROP_TAIL
    for i in range(nd):
        head = p[i] + (R[i] - Q[i]) * s[i]
        tail = s[i] * (R[i] + 1) + p[i] - d[i] * (ks[i] - 1) - 1 - op[i]
        lead = (slice(None),) * (2 + i)
        if head:
            y = g.call_function(operator.getitem, (y, lead + (slice(head, None),)))
        if tail:
            y = g.call_function(operator.getitem, (y, lead + (slice(None, -tail),)))
    return y, [n] + chain


def _may_write(gm: fx.GraphModule, n: Node) -> bool:
    """`n` might write into an operand. Conservative: there is no example input here to watch it on."""
    if n.op == "call_module":
        m = gm.get_submodule(n.target)
        return bool(getattr(m, "inplace", False)) or not type(m).__module__.startswith("torch.")
    if n.op == "call_method":
        return n.target.endswith("_") and (not n.target.startswith("__") or n.target.startswith("__i")
                                           or n.target == "__setitem__")
    if n.op != "call_function":
        return False
    if isinstance(n.target, torch._ops.OpOverload):
        return n.target._schema.is_mutable
    if "out" in n.kwargs or n.kwargs.get("inplace"):
        return True
    name = getattr(n.target, "__name__", "")
    if getattr(n.target, "__module__", None) == "_operator":
        return name in ("setitem", "delitem") or (name.startswith("i") and name not in ("invert", "is_", "is_not", "index"))
    if n.target is getattr:
        return False
    return name.endswith("_") or not (getattr(n.target, "__module__", None) or "torch").startswith("torch")


def subpixel_convtranspose(model, only_quantized: bool = False, baked: Optional[list] = None) -> fx.GraphModule:
    """A copy of `model` with every transposed conv in its sub-pixel form (see the module docstring).

    `model` is an nn.Module (symbolically traced) or an fx.GraphModule, including a
    torch.export `ep.module()` graph. Two moments to apply it:

    * before `prepare_pt2e` (`export_for_streaming(..., subpixel_convtranspose=True)`): the
      quantizer sees plain convs and picks their granularity -- per-channel weights then get
      one scale per (phase, channel);
    * after `convert_pt2e`: a weight that is `dequantize(int tensor)` keeps its integers
      (rearranged, the unused taps at the zero point) and its scales (repeated per phase),
      so the model does the same integer arithmetic as the quantized transposed conv. The
      relu / quantize after it move in front of the interleave, which then moves int8 frames.

    `only_quantized=True` rewrites only the transposed convs of the second kind and leaves
    every other one, without a warning -- what `streamize` does by default.

    The new weights are rearranged copies. `baked` (a list) receives the (node, tensor) pairs they were made from,
    by which `StreamizeResult.check_baked` notices that the model's weights changed afterwards.
    """
    gm = model if isinstance(model, fx.GraphModule) else symbolic_trace(model)
    g = fx.Graph()
    env: dict = {}
    new: dict = {}                               # the sub-pixel weights / biases, by attribute name
    count = 0
    for n in gm.graph.nodes:
        if n in env:                             # an op moved in front of an interleave (_sinkable_chain)
            continue
        a = _conv_transpose_args(gm, n, only_quantized)
        if a is None:
            env[n] = g.node_copy(n, env.__getitem__)
            continue
        a["x"] = env[a["x"]]
        y, replaced = _emit(gm, new, g, n, a, env)
        for r in replaced[:-1]:
            env[r] = None                        # only read by the next op of the chain, which is replaced too
        env[replaced[-1]] = y
        if baked is not None:
            baked += [(n.name, t) for t in _sources(gm, n, a)]
        count += 1
    if count == 0:
        return gm
    g._codegen = gm.graph._codegen
    root = {}
    for n in g.nodes:                            # every attribute / submodule the new graph reads
        if n.op in ("get_attr", "call_module"):
            if n.target in new:
                root[n.target] = new[n.target]
            else:
                obj = gm
                for part in n.target.split("."):
                    obj = getattr(obj, part)
                root[n.target] = obj
    out = fx.GraphModule(root, g, class_name=type(gm).__name__ if isinstance(model, fx.GraphModule) else "SubPixel")
    for n in reversed(list(out.graph.nodes)):    # dead code, but for in-place writes: eliminate_dead_code would
        if not n.users and not n.is_impure() and not _may_write(out, n):
            out.graph.erase_node(n)              # take `a.add_(1)` as a statement for dead
    out.recompile()
    return out


# --------------------------------------------------------------------------------------
# max_pool1d -> max_pool2d (for torch.export)
# --------------------------------------------------------------------------------------

_MAXPOOL1D_FNS = (F.max_pool1d, torch.max_pool1d)


def _maxpool1d_args(gm: fx.GraphModule, n: Node) -> Optional[tuple]:
    if n.op == "call_module":
        m = gm.get_submodule(n.target)
        if not isinstance(m, nn.MaxPool1d) or m.return_indices:
            return None
        return n.args[0], m.kernel_size, m.stride, m.padding, m.dilation, m.ceil_mode
    if n.op == "call_function" and n.target in _MAXPOOL1D_FNS:
        names = ["input", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"]
        b = dict(stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
        b.update(zip(names, n.args))
        b.update({k: v for k, v in n.kwargs.items() if k in names})
        if b["return_indices"] or any(isinstance(b[k], Node) for k in names[1:]):
            return None
        return b["input"], b["kernel_size"], b["stride"], b["padding"], b["dilation"], b["ceil_mode"]
    return None


def _is_dq_per_tensor(n) -> bool:
    return isinstance(n, Node) and n.op == "call_function" and isinstance(n.args[0], Node) and \
        str(n.target).startswith("quantized_decomposed.dequantize_per_tensor")


def maxpool1d_as_2d(model) -> fx.GraphModule:
    """A copy of `model` with every 1d max-pool as the equal 2d one over a unit height.

    max_pool1d(x, k, s, p, d) == max_pool2d(x.unsqueeze(-2), (1, k), (1, s), (0, p), (1, d)).squeeze(-2).
    `export_for_streaming` applies it, because torch.export specialises the time length of a
    max_pool1d and a graph with the length baked into its sizes cannot stream.
    """
    gm = model if isinstance(model, fx.GraphModule) else symbolic_trace(model)
    if not any(_maxpool1d_args(gm, n) is not None for n in gm.graph.nodes):
        return gm
    g = fx.Graph()
    env: dict = {}
    for n in gm.graph.nodes:
        a = _maxpool1d_args(gm, n)
        if a is None:
            env[n] = g.node_copy(n, env.__getitem__)
            continue
        x, k, st, p, d, ceil = a
        one = lambda v: v[0] if isinstance(v, (tuple, list)) else v
        k, p, d = one(k), one(p), one(d)
        st = k if st is None or (isinstance(st, (tuple, list)) and len(st) == 0) else one(st)
        if _is_dq_per_tensor(x):
            # unsqueeze the integer input and re-emit the dequantize, so it still feeds the pool
            # directly -- what integer state and a backend's pattern both look for
            q2 = g.call_method("unsqueeze", (env[x.args[0]], -2))
            x2 = g.node_copy(x, lambda a: q2 if a is x.args[0] else env[a])
        else:
            x2 = g.call_method("unsqueeze", (env[x], -2))
        y = g.call_function(F.max_pool2d, (x2, (1, k), (1, st), (0, p), (1, d), ceil))
        env[n] = g.call_method("squeeze", (y, -2))
    g._codegen = gm.graph._codegen
    root = {}
    for n in g.nodes:
        if n.op in ("get_attr", "call_module"):
            obj = gm
            for part in n.target.split("."):
                obj = getattr(obj, part)
            root[n.target] = obj
    out = fx.GraphModule(root, g, class_name=type(gm).__name__)
    out.recompile()
    return out
