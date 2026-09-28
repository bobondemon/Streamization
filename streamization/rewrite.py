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


def subpixel_weights(weight: torch.Tensor, bias: Optional[torch.Tensor], stride, dilation, groups: int):
    """The sub-pixel conv's (weight, bias, Q per axis) for a transposed conv's weight (Cin, Cout/g, k...)."""
    nd = weight.dim() - 2
    Cin, Cg, *ks = weight.shape
    g = groups
    Cin_g = Cin // g
    s, d = _tup(stride, nd), _tup(dilation, nd)
    Q = [d[a] * (ks[a] - 1) // s[a] for a in range(nd)]
    P = math.prod(s)
    W = weight.new_zeros((g * P * Cg, Cin_g, *[q + 1 for q in Q]))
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


def _conv_transpose_args(gm: fx.GraphModule, n: Node) -> Optional[dict]:
    """The transposed conv's parameters, or None (with a warning) when it cannot be rewritten."""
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
        return dict(nd=nd, x=n.args[0], weight=m.weight, bias=m.bias, stride=m.stride, padding=m.padding,
                    output_padding=m.output_padding, groups=m.groups, dilation=m.dilation, prefix=n.target)
    if n.op == "call_function" and n.target in _FN_TARGETS:
        nd = _FN_TARGETS[n.target]
        names = ["input", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"]
        b = dict(bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
        b.update({k: v for k, v in zip(names, n.args)})
        b.update({k: v for k, v in n.kwargs.items() if k in names})

        def const(v):
            if v is None or not isinstance(v, Node):
                return v
            if v.op != "get_attr":
                raise LookupError
            obj = gm
            for part in v.target.split("."):
                obj = getattr(obj, part)
            return obj
        try:
            weight, bias = const(b["weight"]), const(b["bias"])
        except LookupError:
            warnings.warn(f"{n.name}: transposed conv with a computed weight is left as it is")
            return None
        return dict(nd=nd, x=b["input"], weight=weight, bias=bias, stride=b["stride"], padding=b["padding"],
                    output_padding=b["output_padding"], groups=b["groups"], dilation=b["dilation"], prefix=n.name)
    return None


def _attr(gm: fx.GraphModule, new: dict, name: str, value: torch.Tensor) -> str:
    """A fresh top-level attribute name for `value`, recorded in `new`."""
    name = name.replace(".", "_")
    base, i = name, 0
    while hasattr(gm, name) or name in new:
        i += 1
        name = f"{base}_{i}"
    new[name] = nn.Parameter(value.detach().clone(), requires_grad=value.requires_grad)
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


def _emit(gm: fx.GraphModule, new: dict, g: fx.Graph, n: Node, a: dict) -> Node:
    nd = a["nd"]
    s, d = _tup(a["stride"], nd), _tup(a["dilation"], nd)
    p, op = _tup(a["padding"], nd), _tup(a["output_padding"], nd)
    ks = a["weight"].shape[2:]
    groups = a["groups"]
    Cg = a["weight"].shape[1]
    W, bias, Q = subpixel_weights(a["weight"], a["bias"], s, d, groups)
    _warn_cost(f"transposed conv '{a['prefix']}'", ks, s, d, Q)
    R = [math.ceil((d[i] * (ks[i] - 1) + 1 + op[i]) / s[i]) - 1 for i in range(nd)]
    w_node = g.get_attr(_attr(gm, new, f"{a['prefix']}_subpixel_weight", W))
    b_node = g.get_attr(_attr(gm, new, f"{a['prefix']}_subpixel_bias", bias)) if bias is not None else None
    y = g.call_function(_CONV[nd], (a["x"], w_node, b_node, 1, tuple(R), 1, groups))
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
    return y


def subpixel_convtranspose(model) -> fx.GraphModule:
    """A copy of `model` with every transposed conv in its sub-pixel form (see the module docstring).

    `model` is an nn.Module (symbolically traced) or an fx.GraphModule, including a
    torch.export `ep.module()` graph. Rewrite before `prepare_pt2e`, so the quantizer sees
    plain convs -- or use `export_for_streaming(..., subpixel_convtranspose=True)`.
    """
    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
    g = fx.Graph()
    env: dict = {}
    new: dict = {}                               # the sub-pixel weights / biases, by attribute name
    count = 0
    for n in gm.graph.nodes:
        a = _conv_transpose_args(gm, n)
        if a is None:
            env[n] = g.node_copy(n, env.__getitem__)
            continue
        a["x"] = env[a["x"]]
        env[n] = _emit(gm, new, g, n, a)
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
    out.graph.eliminate_dead_code()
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
    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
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
