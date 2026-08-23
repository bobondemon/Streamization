"""Construct the streaming (and flush) fx.Graph from an analysed graph.

Every temporal node is rewritten into a small sub-graph that keeps a FIFO / overlap /
hidden state, emits only fully-determined frames and returns the new state. Length
arithmetic is emitted as plain python-int nodes so warm-up raggedness works eagerly.
"""
from __future__ import annotations

import copy
import operator
from typing import Any, Optional

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg

from .analysis import Analysis, _convt_consts
from .errors import UnsupportedOpError
from .temporal import Kind, NodeInfo, StateSpec, TemporalSpec

# --------------------------------------------------------------------------------------
# wrapper modules (share parameters with the original modules)
# --------------------------------------------------------------------------------------

_CONV = {1: F.conv1d, 2: F.conv2d}
_CONVT = {1: F.conv_transpose1d, 2: F.conv_transpose2d}
_MAXPOOL = {1: F.max_pool1d, 2: F.max_pool2d}
_AVGPOOL = {1: F.avg_pool1d, 2: F.avg_pool2d}


def _zero_time(v, nd: int, ki: int) -> tuple:
    v = list(v) if isinstance(v, (tuple, list)) else [v] * nd
    if len(v) == 1 and nd > 1:
        v = v * nd
    v[ki] = 0
    return tuple(v)


class _StreamConv(nn.Module):
    """Conv with the time-axis padding removed (other spatial padding kept)."""

    def __init__(self, m: nn.Module, nd: int, ki: int):
        super().__init__()
        self.m = m
        self.nd, self.ki = nd, ki
        self.prepad = None
        if isinstance(m.padding, str):
            self.pad = (0,) * nd
            if m.padding == "same" and nd == 2:
                oi = 1 - ki
                total = m.dilation[oi] * (m.kernel_size[oi] - 1)
                l, r = total // 2, total - total // 2
                # F.pad order: last dim first
                self.prepad = [0, 0, 0, 0]
                pos = (nd - 1 - oi) * 2
                self.prepad[pos], self.prepad[pos + 1] = l, r
        else:
            self.pad = _zero_time(m.padding, nd, ki)

    def forward(self, x):
        if self.prepad is not None:
            x = F.pad(x, self.prepad)
        m = self.m
        return _CONV[self.nd](x, m.weight, m.bias, m.stride, self.pad, m.dilation, m.groups)


class _StreamPool(nn.Module):
    def __init__(self, kind: str, nd: int, ki: int, kernel, stride, padding, dilation=1,
                 count_include_pad=True, divisor_override=None):
        super().__init__()
        self.kind, self.nd = kind, nd
        self.kernel = kernel
        self.stride = kernel if stride is None else stride
        self.pad = _zero_time(padding, nd, ki)
        self.dilation = dilation
        self.count_include_pad = count_include_pad
        self.divisor_override = divisor_override

    def forward(self, x):
        if self.kind == "max":
            return _MAXPOOL[self.nd](x, self.kernel, self.stride, self.pad, self.dilation, False)
        if self.nd == 1:
            return F.avg_pool1d(x, self.kernel, self.stride, self.pad, False, self.count_include_pad)
        return F.avg_pool2d(x, self.kernel, self.stride, self.pad, False, self.count_include_pad, self.divisor_override)


class _StreamConvT(nn.Module):
    """Transposed conv without bias and without time padding / output_padding."""

    def __init__(self, m: nn.Module, nd: int, ki: int):
        super().__init__()
        self.m = m
        self.nd = nd
        self.pad = _zero_time(m.padding, nd, ki)
        self.opad = _zero_time(m.output_padding, nd, ki)

    def forward(self, x):
        m = self.m
        return _CONVT[self.nd](x, m.weight, None, m.stride, self.pad, self.opad, m.groups, m.dilation)


class _FnConvT(nn.Module):
    """Functional transposed conv (weight passed in) without bias / time padding."""

    def __init__(self, nd, ki, stride, padding, output_padding, groups, dilation):
        super().__init__()
        self.nd = nd
        self.stride, self.groups, self.dilation = stride, groups, dilation
        self.pad = _zero_time(padding, nd, ki)
        self.opad = _zero_time(output_padding, nd, ki)

    def forward(self, x, weight):
        return _CONVT[self.nd](x, weight, None, self.stride, self.pad, self.opad, self.groups, self.dilation)


class _AddBias(nn.Module):
    def __init__(self, nd: int, bias_holder: Optional[nn.Module] = None):
        super().__init__()
        self.nd = nd
        self.holder = bias_holder

    def forward(self, y, bias=None):
        b = self.holder.bias if self.holder is not None else bias
        if b is None:
            return y
        shape = [1] * y.dim()
        shape[y.dim() - self.nd - 1] = -1
        return y + b.view(shape)


# --------------------------------------------------------------------------------------
# graph builder
# --------------------------------------------------------------------------------------


class _Builder:
    def __init__(self, gm: GraphModule, an: Analysis, final: bool, root: dict):
        self.gm = gm
        self.an = an
        self.infos = an.infos
        self.final = final
        self.root = root
        self.g = Graph()
        self.env: dict = {}
        self.state_in: dict = {}     # state name -> placeholder node
        self.state_out: dict = {}    # state name -> new value node
        self.nodes = {n.name: n for n in gm.graph.nodes}

    # ---- small emitters ------------------------------------------------------------
    def _int(self, v):
        return v

    def size(self, x: Node, dim: int) -> Node:
        return self.g.call_method("size", (x, dim))

    def sub(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a - b
        return self.g.call_function(operator.sub, (a, b))

    def add(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a + b
        if isinstance(b, int) and b == 0:
            return a
        return self.g.call_function(operator.add, (a, b))

    def mul(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a * b
        if isinstance(b, int) and b == 1:
            return a
        return self.g.call_function(operator.mul, (a, b))

    def floordiv(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return a // b
        if isinstance(b, int) and b == 1:
            return a
        return self.g.call_function(operator.floordiv, (a, b))

    def max_(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return max(a, b)
        return self.g.call_function(max, (a, b))

    def min_(self, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return min(a, b)
        return self.g.call_function(min, (a, b))

    def gt0(self, n):
        if isinstance(n, int):
            return 1 if n > 0 else 0
        return self.g.call_function(operator.gt, (n, 0))

    def cat(self, xs: list, dim: int) -> Node:
        xs = [x for x in xs if x is not None]
        if len(xs) == 1:
            return xs[0]
        return self.g.call_function(torch.cat, (xs, dim))

    def narrow(self, x: Node, dim: int, start, length) -> Node:
        return self.g.call_method("narrow", (x, dim, start, length))

    def pad_time(self, x: Node, dim: int, rank: int, left, right, value: float = 0.0) -> Node:
        if isinstance(left, int) and isinstance(right, int) and left == 0 and right == 0:
            return x
        pad = [0, 0] * (rank - 1 - dim) + [left, right]
        kw = {} if value == 0.0 else {"value": value}
        return self.g.call_function(F.pad, (x, pad), kw)

    def new_module(self, name: str, m: nn.Module) -> str:
        name = name.replace(".", "_")
        base, i = name, 0
        while name in self.root:
            i += 1
            name = f"{base}_{i}"
        self.root[name] = m
        return name

    # ---- main --------------------------------------------------------------------------
    def build(self) -> Graph:
        g = self.g
        order = list(self.gm.graph.nodes)
        # placeholders first (original ones, then the states)
        for n in order:
            if n.op == "placeholder":
                self.env[n] = g.placeholder(n.name)
                self.env[n].meta = dict(n.meta)
        for st in self.an.state_specs:
            self.state_in[st.name] = g.placeholder(st.name)
        for n in order:
            if n.op == "placeholder":
                continue
            if n.op == "output":
                self.emit_output(n)
                continue
            before = set(g.nodes)
            self._emit(n)
            for new in g.nodes:
                if new not in before:
                    new.meta["orig"] = n.name
        return g

    def _emit(self, n: Node) -> None:
        g = self.g
        if True:
            info = self.infos[n.name]
            spec = info.spec
            if n.op == "get_attr":
                self.root[n.target] = _get_attr(self.gm, n.target)
                self.env[n] = g.node_copy(n, self.lookup)
                return
            kind = spec.kind
            if n.op == "call_function" and n.target is operator.getitem and isinstance(self.env.get(n.args[0]), (tuple, list)):
                self.env[n] = self.env[n.args[0]][n.args[1]]
                return
            if kind in (Kind.CONST, Kind.POINTWISE, Kind.LAYOUT) or (kind is Kind.SYNC and not info.needs_sync):
                self.emit_copy(n, info)
            elif kind is Kind.SYNC:
                self.emit_sync(n, info)
            elif kind is Kind.WINDOW:
                self.emit_window(n, info)
            elif kind is Kind.RNN:
                self.emit_rnn(n, info)
            elif kind is Kind.CONVT:
                self.emit_convt(n, info)
            elif kind is Kind.UPSAMPLE:
                self.emit_upsample(n, info)
            elif kind is Kind.CROP_HEAD:
                self.emit_crop_head(n, info)
            elif kind is Kind.CROP_TAIL:
                self.emit_crop_tail(n, info)
            else:
                raise UnsupportedOpError(n.name, f"builder has no recipe for {kind}")

    def lookup(self, n: Node):
        v = self.env[n]
        if isinstance(v, (tuple, list)):
            raise UnsupportedOpError(n.name, "tuple value used directly")
        return v

    def _copy_with(self, n: Node, local: dict) -> Node:
        new = self.g.node_copy(n, lambda a: local[a] if a in local else self.lookup(a))
        return new

    def _register_module_node(self, n: Node):
        if n.op == "call_module":
            m = self.gm.get_submodule(n.target)
            if getattr(m, "inplace", False):
                m = copy.copy(m)
                m.inplace = False
            self.root[n.target] = m

    # ---- copies ------------------------------------------------------------------------
    def emit_copy(self, n: Node, info: NodeInfo):
        spec = info.spec
        self._register_module_node(n)
        if n.op == "call_method" and isinstance(n.target, str) and n.target.endswith("_") and not n.target.startswith("__"):
            new = self.g.create_node("call_method", n.target[:-1], map_arg(n.args, self.lookup), map_arg(n.kwargs, self.lookup), n.name)
            new.meta = dict(n.meta)
            self.env[n] = new
            return
        if spec.extra.get("rewrite_time_size") and spec.out_time_dim is not None:
            x = n.args[0]
            t_in = spec.time_dim
            shape = list(n.args[1:]) if len(n.args) > 2 or not isinstance(n.args[1], (tuple, list)) else list(n.args[1])
            as_tuple = len(n.args) == 2 and isinstance(n.args[1], (tuple, list))
            xn = self.lookup(x)
            shape = list(map_arg(shape, self.lookup))
            shape[spec.out_time_dim] = self.size(xn, t_in)
            args = (xn, tuple(shape)) if as_tuple else (xn, *shape)
            new = self.g.create_node(n.op, n.target, args, map_arg(n.kwargs, self.lookup), n.name)
            new.meta = dict(n.meta)
            self.env[n] = new
            return
        self.env[n] = self._copy_with(n, {})

    def emit_output(self, n: Node):
        out = map_arg(n.args[0], self.lookup)
        states = [self.state_out[st.name] for st in self.an.state_specs]
        self.g.output((out, *states))

    # ---- SYNC --------------------------------------------------------------------------
    def emit_sync(self, n: Node, info: NodeInfo):
        self._register_module_node(n)
        by_src = {st.name.split(f"_{n.name}_sync_", 1)[1]: st for st in info.states}
        local = {}
        bufs = []
        seen = set()
        for a in n.all_input_nodes:
            ia = self.infos[a.name]
            if a.name in seen or ia.spec is None or ia.spec.out_time_dim is None or ia.S is None:
                continue
            seen.add(a.name)
            t = ia.spec.out_time_dim
            st = by_src.get(a.name)
            x = self.lookup(a)
            buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
            bufs.append((st, a, t, buf, self.size(buf, t)))
        m = None
        for _, _, _, _, L in bufs:
            m = L if m is None else self.min_(m, L)
        for st, a, t, buf, L in bufs:
            local[a] = self.narrow(buf, t, 0, m)
            if st is not None:
                self.state_out[st.name] = self.narrow(buf, t, m, self.sub(L, m))
        self.env[n] = self._copy_with(n, local)

    # ---- WINDOW ------------------------------------------------------------------------
    def emit_window(self, n: Node, info: NodeInfo):
        spec: TemporalSpec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        st = info.states[0]
        v = spec.pad_value
        buf = self.cat([self.state_in[st.name], x], t)
        if self.final and spec.pr > 0:
            buf = self.pad_time(buf, t, rank, 0, spec.pr, v)
        L = self.size(buf, t)
        k_cnt = spec.k_eff if self.final else spec.k_fwd
        n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
        pb = self.pad_time(buf, t, rank, 0, self.max_(0, self.sub(spec.k_eff, L)), v)
        y_full = self.emit_window_compute(n, spec, pb)
        self.env[n] = self.narrow(y_full, t, 0, n_out)
        consumed = self.mul(n_out, spec.s)
        if self.final:                       # k < s may "consume" beyond the buffer during flush
            consumed = self.min_(consumed, L)
        self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))

    def emit_window_compute(self, n: Node, spec: TemporalSpec, pb: Node) -> Node:
        c = spec.compute
        typ = c["type"]
        ki = spec.kernel_index
        if typ == "conv_module":
            m = self.gm.get_submodule(c["target"])
            name = self.new_module(f"{c['target']}__stream", _StreamConv(m, c["nd"], ki))
            return self.g.call_module(name, (pb,))
        if typ == "pool_module":
            m = self.gm.get_submodule(c["target"])
            w = _StreamPool(c["kind"], c["nd"], ki, m.kernel_size, m.stride, m.padding, getattr(m, "dilation", 1),
                            getattr(m, "count_include_pad", True), getattr(m, "divisor_override", None))
            name = self.new_module(f"{c['target']}__stream", w)
            return self.g.call_module(name, (pb,))
        if typ == "conv_fn":
            b = c["bound"]
            nd = c["nd"]
            pad = b["padding"]
            if isinstance(pad, str):
                if pad == "same" and nd == 2:
                    raise UnsupportedOpError(n.name, "functional conv2d with padding='same' is not supported; use nn.Conv2d")
                pad = 0
            args = (pb, self.lookup(b["weight"]), self.lookup(b["bias"]) if isinstance(b["bias"], Node) else b["bias"],
                    b["stride"], _zero_time(pad, nd, ki), b["dilation"], b["groups"])
            return self.g.call_function(n.target, args)
        if typ == "pool_fn":
            b = c["bound"]
            nd = c["nd"]
            if c["kind"] == "max":
                w = _StreamPool("max", nd, ki, b["kernel_size"], b["stride"], b["padding"], b["dilation"])
            else:
                w = _StreamPool("avg", nd, ki, b["kernel_size"], b["stride"], b["padding"], 1, b["count_include_pad"], b["divisor_override"])
            name = self.new_module(f"{n.name}__stream", w)
            return self.g.call_module(name, (pb,))
        if typ == "pad":
            pad = list(c["pad"])
            e = c["e"]
            if 2 * e + 1 < len(pad):
                pad[2 * e] = 0
                pad[2 * e + 1] = 0
            if not any(pad):
                return pb
            kw = {"mode": c["mode"]}
            if c["value"] is not None:
                kw["value"] = c["value"]
            return self.g.call_function(F.pad, (pb, tuple(pad)), kw)
        raise UnsupportedOpError(n.name, f"unknown window compute {typ}")

    def _time_src(self, n: Node, t: int) -> Node:
        for a in n.all_input_nodes:
            info = self.infos[a.name]
            if info.spec is not None and info.spec.out_time_dim == t and info.S is not None:
                return a
        raise UnsupportedOpError(n.name, "no time-bearing input")

    # ---- RNN ---------------------------------------------------------------------------
    def emit_rnn(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        self.root[n.target] = self.gm.get_submodule(n.target)
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        lstm = spec.compute["lstm"]
        if lstm:
            h_in = tuple(self.state_in[st.name] for st in info.states)
        else:
            h_in = self.state_in[info.states[0].name]
        out = self.g.call_module(n.target, (x1, h_in))
        y = self.g.call_function(operator.getitem, (out, 0))
        h1 = self.g.call_function(operator.getitem, (out, 1))
        gate = self.gt0(nfr)

        def select(new, old):
            # old + (new - old) * (n > 0)
            d = self.g.call_function(operator.sub, (new, old))
            return self.g.call_function(operator.add, (old, self.g.call_function(operator.mul, (d, gate))))

        y_out = self.narrow(y, t, 0, nfr)
        if lstm:
            hs = tuple(self.g.call_function(operator.getitem, (h1, i)) for i in range(2))
            new_h = tuple(select(hs[i], h_in[i]) for i in range(2))
            for st, v in zip(info.states, new_h):
                self.state_out[st.name] = v
            self.env[n] = (y_out, new_h)
        else:
            new_h = select(h1, h_in)
            self.state_out[info.states[0].name] = new_h
            self.env[n] = (y_out, new_h)

    # ---- CONVT -------------------------------------------------------------------------
    def emit_convt(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        tau, D, h = _convt_consts(spec)
        c = spec.compute
        nd = c["nd"]
        ki = spec.kernel_index
        states = {st.role: st for st in info.states}
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        if c["type"] == "convt_module":
            m = self.gm.get_submodule(c["target"])
            name = self.new_module(f"{c['target']}__stream", _StreamConvT(m, nd, ki))
            full = self.g.call_module(name, (x1,))
            bias_mod = _AddBias(nd, m)
            bias_args = ()
        else:
            b = c["bound"]
            w = _FnConvT(nd, ki, b["stride"], b["padding"], b["output_padding"], b["groups"], b["dilation"])
            name = self.new_module(f"{n.name}__stream", w)
            full = self.g.call_module(name, (x1, self.lookup(b["weight"])))
            bias_mod = _AddBias(nd, None)
            bias_args = (self.lookup(b["bias"]),) if isinstance(b["bias"], Node) else ()
        Lf = self.max_(0, self.add(self.mul(self.sub(nfr, 1), spec.s), spec.k_eff))
        full = self.narrow(full, t, 0, Lf)
        full = self.g.call_function(operator.mul, (full, self.gt0(nfr)))
        ns = self.mul(nfr, spec.s)
        tail = self.state_in[states["tail"].name]
        ext = self.pad_time(tail, t, rank, 0, ns)                          # tau + n*s
        head = self.g.call_function(operator.add, (self.narrow(ext, t, 0, Lf), full))
        rest = self.narrow(ext, t, Lf, self.sub(self.add(tau, ns), Lf))
        acc = self.cat([head, rest], t)
        if self.final:
            e1 = self.pad_time(acc, t, rank, 0, spec.op)
            self.state_out[states["tail"].name] = self.narrow(acc, t, 0, 0)
        else:
            e1 = self.narrow(acc, t, 0, ns)
            self.state_out[states["tail"].name] = self.narrow(acc, t, ns, tau)
        # drop the first p frames (once)
        if "drop" in states:
            drop = self.state_in[states["drop"].name]
            Ld = self.size(drop, 0)
            Le = self.size(e1, t)
            d = self.min_(Ld, Le)
            e2 = self.narrow(e1, t, d, self.sub(Le, d))
            self.state_out[states["drop"].name] = self.narrow(drop, 0, 0, self.sub(Ld, d))
        else:
            e2 = e1
        # hold back h frames (final: drop the last D)
        if "hold" in states:
            buf = self.cat([self.state_in[states["hold"].name], e2], t)
        else:
            buf = e2
        Lb = self.size(buf, t)
        keep = D if self.final else h
        if keep > 0:
            m = self.max_(0, self.sub(Lb, keep))
            y = self.narrow(buf, t, 0, m)
            if "hold" in states:
                self.state_out[states["hold"].name] = self.narrow(buf, t, m, self.sub(Lb, m))
        else:
            y = buf
            if "hold" in states:
                self.state_out[states["hold"].name] = self.narrow(buf, t, Lb, 0)
        bname = self.new_module(f"{n.name}__bias", bias_mod)
        self.env[n] = self.g.call_module(bname, (y, *bias_args))

    # ---- UPSAMPLE ----------------------------------------------------------------------
    def emit_upsample(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        if spec.compute["type"] == "upsample_module":
            self.root[n.target] = self.gm.get_submodule(n.target)
            y = self.g.call_module(n.target, (x1,))
        else:
            y = self._copy_with(n, {src: x1})
        self.env[n] = self.narrow(y, t, 0, self.mul(nfr, spec.f))

    # ---- CROP --------------------------------------------------------------------------
    def emit_crop_head(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        st = info.states[0]
        drop = self.state_in[st.name]
        Ld = self.size(drop, 0)
        Lx = self.size(x, t)
        d = self.min_(Ld, Lx)
        self.env[n] = self._rest_index(spec, self.narrow(x, t, d, self.sub(Lx, d)))
        self.state_out[st.name] = self.narrow(drop, 0, 0, self.sub(Ld, d))

    def _rest_index(self, spec: TemporalSpec, y: Node) -> Node:
        rest = spec.extra.get("rest_index")
        if rest is None:
            return y
        return self.g.call_function(operator.getitem, (y, rest))

    def emit_crop_tail(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        st = info.states[0]
        buf = self.cat([self.state_in[st.name], x], t)
        Lb = self.size(buf, t)
        m = self.max_(0, self.sub(Lb, spec.crop))
        self.env[n] = self._rest_index(spec, self.narrow(buf, t, 0, m))
        self.state_out[st.name] = self.narrow(buf, t, m, self.sub(Lb, m))


def _get_attr(gm, target: str):
    obj = gm
    for a in target.split("."):
        obj = getattr(obj, a)
    return obj


def build_graphs(gm: GraphModule, an: Analysis) -> tuple:
    """Return (forward_gm, flush_gm) sharing one root dict of modules / parameters."""
    root: dict = {}
    fwd = _Builder(gm, an, final=False, root=root).build()
    fls = _Builder(gm, an, final=True, root=root).build()
    fwd.lint()
    fls.lint()
    fgm = GraphModule(root, fwd, class_name="StreamForward")
    lgm = GraphModule(root, fls, class_name="StreamFlush")
    fgm.eval()
    lgm.eval()
    return fgm, lgm
