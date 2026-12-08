"""Construct the streaming (and flush) fx.Graph from an analysed graph.

Every temporal node is rewritten into a small sub-graph that keeps a FIFO / overlap /
hidden state, emits only fully-determined frames and returns the new state. Length
arithmetic is emitted as plain python-int nodes so warm-up raggedness works eagerly.
"""
from __future__ import annotations

import copy
import operator
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg

from .analysis import Analysis, _convt_consts
from .registry.recipes.emit import EmitCtx, lookup_recipe
from .errors import UnsupportedOpError
from .inplace import WRITES
from .temporal import Kind, NodeInfo, TemporalSpec

# --------------------------------------------------------------------------------------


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
        self.decoded: set = set()    # dequantize nodes re-emitted on an integer state (see _decode)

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
        # a dequantize of the chunk whose only readers now decode the integer state instead
        for dq in self.decoded:
            copy_ = self.env.get(dq)
            if isinstance(copy_, Node) and not copy_.users:
                g.erase_node(copy_)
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
            if n.meta.get(WRITES) and kind not in (Kind.CONST, Kind.POINTWISE, Kind.LAYOUT, Kind.SYNC):
                # the private clone covers a copy, not a buffer assembled from a FIFO
                raise UnsupportedOpError(n.name, f"writes in place, which a {kind.value} op cannot: it would edit its state")
            if n.op == "call_function" and n.target is operator.getitem and isinstance(self.env.get(n.args[0]), (tuple, list)):
                self.env[n] = self.env[n.args[0]][n.args[1]]
                return
            if spec.extra.get("resize_h0"):
                self.emit_framewise_rnn(n, info)
            elif kind in (Kind.CONST, Kind.POINTWISE, Kind.LAYOUT) or (kind is Kind.SYNC and not info.needs_sync):
                self.emit_copy(n, info)
            elif kind is Kind.SYNC:
                self.emit_sync(n, info)
            elif kind is Kind.WINDOW:
                self.emit_window(n, info)
            elif kind is Kind.RNN:
                self.emit_rnn(n, info)
            elif kind is Kind.SCAN:
                self.emit_scan(n, info)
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
        if spec.extra.get("rewrite_time_size") and spec.out_time_dim is not None:
            x = n.args[0]
            t_in = spec.time_dim
            shape = list(n.args[1:]) if len(n.args) > 2 or not isinstance(n.args[1], (tuple, list)) else list(n.args[1])
            as_tuple = len(n.args) == 2 and isinstance(n.args[1], (tuple, list))
            xn = self.lookup(x)
            shape = list(map_arg(shape, self.lookup))
            for i, d in enumerate(shape):            # a -1 is ambiguous in an empty chunk; the other dims are fixed
                if isinstance(d, int) and d == -1 and i not in (spec.out_time_dim, info.batch_dim):
                    shape[i] = info.shape[i]
            fold = spec.extra.get("fold")            # time folded into / unfolded from the batch dim
            if fold is None:
                shape[spec.out_time_dim] = self.size(xn, t_in)
            elif fold[0] == "fold":
                shape[spec.out_time_dim] = self.mul(self.size(xn, fold[1]), self.size(xn, t_in))
            else:
                bsz = shape[fold[1]]
                if isinstance(bsz, int) and bsz <= 0:
                    raise UnsupportedOpError(n.name, "unfolding time from the batch dim needs an explicit batch size "
                                                     "(not -1) in the reshape")
                shape[spec.out_time_dim] = self.floordiv(self.size(xn, t_in), bsz)
            args = (xn, tuple(shape)) if as_tuple else (xn, *shape)
            new = self.g.create_node(n.op, n.target, args, map_arg(n.kwargs, self.lookup), n.name)
            new.meta = dict(n.meta)
            self.env[n] = new
            return
        self.env[n] = self._copy_with(n, {})

    def emit_framewise_rnn(self, n: Node, info: NodeInfo):
        """An ATen-form RNN over frames folded into its batch: a copy whose zero h0 has the live batch (= rows)."""
        x = self.lookup(n.args[0])
        rows = self.size(x, 0 if n.args[8] else 1)            # batch_first
        local = {}
        for z in (a for a in n.all_input_nodes if a.name in info.spec.extra["resize_h0"]):
            shape = list(z.args[0])
            shape[1] = rows                                     # (layers * dirs, batch, hidden)
            local[z] = self.g.call_function(z.target, (shape,), dict(z.kwargs))
        self.env[n] = self._copy_with(n, local)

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
            dec = info.spec.extra.get("int_state", {}).get(a.name) if st is not None else None
            x = self.lookup(dec.q if dec is not None else a)
            buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
            bufs.append((st, a, t, buf, self.size(buf, t), dec))
        m = None
        for *_, L, _ in bufs:
            m = L if m is None else self.min_(m, L)
        for st, a, t, buf, L, dec in bufs:
            local[a] = self._decode(dec, self.narrow(buf, t, 0, m))
            if st is not None:
                self.state_out[st.name] = self.narrow(buf, t, m, self.sub(L, m))
        self.env[n] = self._copy_with(n, local)

    # ---- WINDOW ------------------------------------------------------------------------
    def emit_window(self, n: Node, info: NodeInfo):
        spec: TemporalSpec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        dec = spec.extra.get("int_state")         # buffer the dequantize's integer input instead
        x = self.lookup(dec.q if dec is not None else src)
        rank = len(self.infos[src.name].shape)
        st = info.states[0]
        v = spec.pad_value if dec is None else st.init_value
        buf = self.cat([self.state_in[st.name], x], t)
        if self.final and spec.pr > 0:
            buf = self.pad_time(buf, t, rank, 0, spec.pr, v)
        L = self.size(buf, t)
        k_cnt = spec.k_eff if self.final else spec.k_fwd
        n_out = self.max_(0, self.add(self.floordiv(self.sub(L, k_cnt), spec.s), 1))
        pb = self._decode(dec, self.pad_time(buf, t, rank, 0, self.max_(0, self.sub(spec.k_eff, L)), v))
        y_full = self.emit_window_compute(n, spec, pb)
        self.env[n] = self.narrow(y_full, t, 0, n_out)
        consumed = self.mul(n_out, spec.s)
        if self.final:                       # k < s may "consume" beyond the buffer during flush
            consumed = self.min_(consumed, L)
        self.state_out[st.name] = self.narrow(buf, t, consumed, self.sub(L, consumed))

    def _decode(self, dec, x_int: Node) -> Node:
        """Re-emit the dequantize `dec.node` on an integer buffer (identity when there is no decoder)."""
        if dec is None:
            return x_int
        self.decoded.add(dec.node)
        return self.g.node_copy(dec.node, lambda a: x_int if a is dec.q else self.lookup(a))

    def emit_window_compute(self, n: Node, spec: TemporalSpec, pb: Node) -> Node:
        """Hand the buffered, padded input to the op's registered recipe."""
        recipe = lookup_recipe(Kind.WINDOW, spec, n)
        return recipe(self._emit_ctx(n, spec, pb))

    def _emit_ctx(self, n: Node, spec: TemporalSpec, x: Node, src: Node = None) -> EmitCtx:
        return EmitCtx(self, n, spec, x, src)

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
        fn = spec.recipe_args.get("fn")          # an ATen RNN op (torch.export) instead of a module
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        lstm = spec.recipe_args["lstm"]
        if lstm:
            h_in = tuple(self.state_in[st.name] for st in info.states)
        else:
            h_in = self.state_in[info.states[0].name]
        if fn is None:
            self.root[n.target] = self.gm.get_submodule(n.target)
            out = self.g.call_module(n.target, (x1, h_in))
        else:
            rest = map_arg(n.args[2:], self.lookup)
            out = self.g.call_function(fn, (x1, list(h_in) if lstm else h_in, *rest))
        y = self.g.call_function(operator.getitem, (out, 0))
        if fn is not None and lstm:              # flat (out, h, c)
            h1 = tuple(self.g.call_function(operator.getitem, (out, i)) for i in (1, 2))
        else:
            h1 = self.g.call_function(operator.getitem, (out, 1))
        gate = self.gt0(nfr)

        def select(new, old):
            # old + (new - old) * (n > 0)
            d = self.g.call_function(operator.sub, (new, old))
            return self.g.call_function(operator.add, (old, self.g.call_function(operator.mul, (d, gate))))

        y_out = self.narrow(y, t, 0, nfr)
        if lstm:
            hs = h1 if isinstance(h1, tuple) else tuple(self.g.call_function(operator.getitem, (h1, i)) for i in range(2))
            new_h = tuple(select(hs[i], h_in[i]) for i in range(2))
            for st, v in zip(info.states, new_h):
                self.state_out[st.name] = v
            self.env[n] = (y_out, *new_h) if fn is not None else (y_out, new_h)
        else:
            new_h = select(h1, h_in)
            self.state_out[info.states[0].name] = new_h
            self.env[n] = (y_out, new_h)

    # ---- SCAN --------------------------------------------------------------------------
    def emit_scan(self, n: Node, info: NodeInfo):
        """cumsum along time: out = cumsum(chunk) + acc, and the new acc is the last output frame.

        An empty chunk is padded to one zero frame, so the last frame is then the old acc itself and no gate is needed.
        """
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        acc = self.state_in[info.states[0].name]
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        if spec.recipe_args["type"] == "linear_scan":
            return self._emit_decay_scan(n, info, x1, acc, nfr)
        if spec.recipe_args["type"] == "gated_scan":
            return self._emit_gated_scan(n, info, x1, acc, nfr)
        dtype = spec.recipe_args.get("dtype")
        run = self.g.call_function(torch.cumsum, (x1, t), {} if dtype is None else {"dtype": dtype})
        full = self.g.call_function(operator.add, (run, acc))
        self.state_out[info.states[0].name] = self.narrow(full, t, self.sub(self.max_(nfr, 1), 1), 1)
        self.env[n] = self.narrow(full, t, 0, nfr)

    def _emit_decay_scan(self, n: Node, info: NodeInfo, x1: Node, acc: Node, nfr):
        """s_j = decay * s_{j-1} + x_j from s_{-1} = acc: run the op over [acc, chunk], where the accumulator plays the part of
        frame 0 (s_0 = acc), and drop that frame. An empty chunk was padded to one zero frame, which would still decay the
        state, so unlike cumsum the new accumulator is gated on the chunk being non-empty.
        """
        spec = info.spec
        t = spec.time_dim
        run = self.g.call_function(torch.ops.streamization.linear_scan.default,
                                   (self.cat([acc, x1], t), spec.recipe_args["decay"], t))
        n1 = self.max_(nfr, 1)
        full = self.narrow(run, t, 1, n1)
        last = self.narrow(full, t, self.sub(n1, 1), 1)
        d = self.g.call_function(operator.sub, (last, acc))
        self.state_out[info.states[0].name] = self.g.call_function(
            operator.add, (acc, self.g.call_function(operator.mul, (d, self.gt0(nfr)))))
        self.env[n] = self.narrow(full, t, 0, nfr)

    def _emit_gated_scan(self, n: Node, info: NodeInfo, x1: Node, acc: Node, nfr):
        """s_j = exp(la_j) * s_{j-1} + x_j from s_{-1} = acc: run the op over [(acc, 0), chunk], where the accumulator plays
        the part of frame 0 (x = acc, la = 0, so s_0 = acc), and drop that frame. The zero frame that pads an empty chunk is
        the pair (0, 0), which leaves the state as it is, so no gate is needed.
        """
        spec = info.spec
        t, to = spec.time_dim, spec.out_time_dim             # the packed input's time dim, and x's
        pair = self.g.call_function(torch.stack, ([acc, self.g.call_function(torch.zeros_like, (acc,))], 0))
        run = self.g.call_function(torch.ops.streamization.gated_scan.default, (self.cat([pair, x1], t), to))
        n1 = self.max_(nfr, 1)
        full = self.narrow(run, to, 1, n1)
        self.state_out[info.states[0].name] = self.narrow(full, to, self.sub(n1, 1), 1)
        self.env[n] = self.narrow(full, to, 0, nfr)

    # ---- CONVT -------------------------------------------------------------------------
    def emit_convt(self, n: Node, info: NodeInfo):
        spec = info.spec
        t = spec.time_dim
        src = self._time_src(n, t)
        x = self.lookup(src)
        rank = len(self.infos[src.name].shape)
        tau, D, h = _convt_consts(spec)
        states = {st.role: st for st in info.states}
        nfr = self.size(x, t)
        x1 = self.pad_time(x, t, rank, 0, self.max_(0, self.sub(1, nfr)))
        full, bias_mod, bias_args = lookup_recipe(Kind.CONVT, spec, n)(self._emit_ctx(n, spec, x1, src))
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
        y = lookup_recipe(Kind.UPSAMPLE, spec, n)(self._emit_ctx(n, spec, x1, src))
        self.env[n] = self.narrow(y, spec.out_time_dim, 0, self.mul(nfr, spec.f))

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
        dec = spec.extra.get("int_state")
        x = self.lookup(dec.q if dec is not None else src)
        st = info.states[0] if info.states else None          # none when flush alone brings every dropped frame
        buf = self.cat([self.state_in[st.name], x], t) if st is not None else x
        Lb = self.size(buf, t)
        # forward keeps `hold` frames back; flush drops all `crop`, the frames it brings included (analysis._flush_lb)
        m = self.max_(0, self.sub(Lb, spec.crop if self.final else spec.extra["hold"]))
        self.env[n] = self._rest_index(spec, self._decode(dec, self.narrow(buf, t, 0, m)))
        if st is not None:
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
