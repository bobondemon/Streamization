"""Temporal analysis of a classified graph.

For every node we compute
  S      : net-input frames per output frame (Fraction; cumulative stride)
  a, b   : receptive-field offsets in net-input frames relative to the anchor j*S
  d      : emission delay in net-input frames: N(T) >= (T - d)/S
  N(T)   : frames emitted after the network has seen T input frames (greedy FIFO semantics)
and from these the minimal hop H, per-node per-call frame counts, sync decisions and
the size (init / steady / max) of every carried state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import torch
from torch.fx import Node

from .errors import AlignmentError, UnsupportedOpError
from .temporal import NEG_INF, Kind, NodeInfo, StateSpec, TemporalSpec


def _lcm(a: int, b: int) -> int:
    return a * b // math.gcd(a, b)


@dataclass
class Analysis:
    infos: dict                      # name -> NodeInfo (topological order)
    order: list
    input_name: str
    output_node: str
    min_hop: int
    hop: int
    T_warm: int                      # input frames from which every count is periodic
    T_max: int
    state_specs: list = field(default_factory=list)
    output_infos: list = field(default_factory=list)   # time-bearing tensors returned by the graph
    example_batch: Optional[int] = None
    baked: list = field(default_factory=list)   # (node, tensor) whose values went into a state

    # ---- summary -----------------------------------------------------------------
    @property
    def S_out(self) -> Optional[Fraction]:
        return self.output_infos[0].S if self.output_infos else None

    @property
    def lookahead(self) -> Optional[float]:
        return self.output_infos[0].lookahead if self.output_infos else None

    @property
    def receptive_field(self) -> Optional[float]:
        return self.output_infos[0].rf if self.output_infos else None

    def sync_details(self) -> list:
        """Per multi-input (SYNC) node: each branch's RF offsets, centre and inserted delay (frames of that branch)."""
        out = []
        for name in self.order:
            info = self.infos[name]
            if info.spec is None or info.spec.kind is not Kind.SYNC or not info.sync_surplus:
                continue
            branches = []
            for src, surplus in info.sync_surplus.items():
                i = self.infos[src]
                centre = None if i.a == NEG_INF else (i.a + i.b) / 2
                branches.append({"input": src, "a": i.a, "b": i.b, "centre": centre,
                                 "delay_steady": int(surplus[self.T_max]), "delay_max": int(surplus.max())})
            centres = {b["centre"] for b in branches if b["centre"] is not None}
            out.append({"node": name, "S": info.S, "branches": branches, "misaligned": len(centres) > 1,
                        "centre_spread": (max(centres) - min(centres)) if centres else Fraction(0)})
        return out

    @property
    def keeping_bytes_steady(self) -> int:
        return sum(s.bytes_steady for s in self.state_specs)

    @property
    def keeping_bytes_max(self) -> int:
        return sum(s.bytes_max for s in self.state_specs)


# --------------------------------------------------------------------------------------
# pass 1: S, a, b, d
# --------------------------------------------------------------------------------------


def _time_inputs(node: Node, infos: dict) -> list:
    """[(NodeInfo, time_dim)] of time-bearing tensor inputs of `node` (deduplicated, arg order)."""
    from torch.utils._pytree import tree_flatten
    leaves, _ = tree_flatten((node.args, node.kwargs))
    out, seen = [], set()
    for l in leaves:
        if isinstance(l, Node) and l.name not in seen:
            info = infos[l.name]
            if info.spec is not None and info.spec.out_time_dim is not None and info.S is not None:
                out.append((info, info.spec.out_time_dim))
                seen.add(l.name)
    return out


def _convt_consts(spec: TemporalSpec) -> tuple:
    tau = max(spec.k_eff - spec.s, 0)
    D = spec.p + max(0, spec.s - spec.k_eff)
    h = max(0, D - tau - spec.op)
    return tau, D, h


def _pass_rf(node: Node, info: NodeInfo, infos: dict) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.S, info.a, info.b, info.delay = Fraction(1), Fraction(0), Fraction(0), Fraction(0)
        spec.extra["flush_lb"] = 0
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    if spec.extra.get("outputs") is not None:     # RNN module node: treat like its y output
        pass
    _rf_rule(node, info, infos, ins)
    spec.extra["flush_lb"] = _flush_lb(spec, ins)


def _flush_lb(spec: TemporalSpec, ins: list) -> int:
    """A lower bound on the frames a node emits only at flush, once it has emitted any in forward calls: the frames that
    depend on some layer's right padding. A stride-1 window adds its `pr` (offline it gives L + pl + pr - k + 1 frames,
    forward pl + N - k + 1); a count-preserving op with one time input passes its input's on; a tail crop takes its own
    off. Anything else (a stride, a merge) counts as 0, which is always a safe bound."""
    if len(ins) != 1:
        return 0
    F_in = ins[0][0].spec.extra.get("flush_lb", 0)
    k = spec.kind
    if k in (Kind.POINTWISE, Kind.LAYOUT, Kind.SCAN, Kind.RNN):
        return F_in
    if k is Kind.WINDOW and spec.s == 1:
        return F_in + spec.pr
    if k is Kind.CROP_TAIL:
        return max(0, F_in - spec.crop)
    return 0


def _check_length_slice(node: Node, spec: TemporalSpec, src: Node, infos: dict) -> None:
    """A slice to another tensor's length is a constant crop only if the two lengths differ by a constant for every L
    (`helpers.length_slice_spec` saw two lengths only). They do when one tensor comes from the other through ops that all
    keep its frame rate (each adds a constant), or when nothing upstream changes the rate. A stride and an upsample on
    the way may cancel in the rate yet not in the length (2 * floor(L / 2))."""
    by_name = {n.name: n for n in node.graph.nodes}
    read = by_name[spec.extra["length_of"]]

    def ancestors(n: Node) -> set:
        seen, todo = set(), [n]
        while todo:
            a = todo.pop()
            if a.name not in seen:
                seen.add(a.name)
                todo.extend(a.all_input_nodes)
        return seen

    def descendants(n: Node) -> set:
        seen, todo = set(), [n]
        while todo:
            a = todo.pop()
            if a.name not in seen:
                seen.add(a.name)
                todo.extend(a.users)
        return seen

    def same_rate(names, S) -> Optional[str]:
        return next((m for m in names if infos.get(m) is not None and infos[m].S is not None and infos[m].S != S), None)

    up_src, up_read = ancestors(src), ancestors(read)
    if read.name in up_src:
        bad = same_rate(up_src & descendants(read), infos[read.name].S)
    elif src.name in up_read:
        bad = same_rate(up_read & descendants(src), infos[src.name].S)
    else:
        bad = same_rate(up_src | up_read, Fraction(1))
    if bad is not None:
        raise UnsupportedOpError(node.name, f"slices the time axis to the length of '{read.name}', but '{bad}' on the way "
                                            "runs at another frame rate, so the two lengths may differ by a number of "
                                            "frames that depends on the length")


def _rf_rule(node: Node, info: NodeInfo, infos: dict, ins: list) -> None:
    spec = info.spec
    k = spec.kind
    src, _ = ins[0]
    S, a, b = src.S, src.a, src.b
    info.delay = src.delay            # what each kind below adds is read off its count rule in `_pass_counts`
    if k is Kind.SYNC:
        for other, _ in ins[1:]:
            if other.S != S:
                raise AlignmentError(node.name, f"inputs have different frame rates ({src.name}: S={S}, {other.name}: S={other.S})")
        a = min(i.a for i, _ in ins)
        b = max(i.b for i, _ in ins)
        info.S, info.a, info.b = S, a, b
        info.delay = max(i.delay for i, _ in ins)
    elif k in (Kind.POINTWISE, Kind.LAYOUT) or node.meta.get("frame_counter"):     # a counter reads no values (positions.py)
        info.S, info.a, info.b = S, a, b
    elif k is Kind.WINDOW:
        info.S = S * spec.s
        info.a = a - spec.pl * S if a != NEG_INF else NEG_INF
        info.b = b + (spec.k_eff - 1 - spec.pl) * S
        info.delay += (spec.k_fwd - 1 - spec.pl) * S    # k < s reads k frames but waits for s
    elif k is Kind.CONVT:
        info.S = S / spec.s
        info.a = a + Fraction(spec.p - spec.k_eff + 1, spec.s) * S if a != NEG_INF else NEG_INF
        info.b = b + Fraction(spec.p, spec.s) * S
        _, _, h = _convt_consts(spec)
        info.delay += Fraction(spec.p + h, spec.s) * S
    elif k is Kind.UPSAMPLE:
        info.S = S / spec.f
        info.a = a - Fraction(spec.f - 1, spec.f) * S if a != NEG_INF else NEG_INF
        info.b = b
    elif k is Kind.CROP_HEAD:
        info.S = S
        info.a = a + spec.crop * S if a != NEG_INF else NEG_INF
        info.b = b + spec.crop * S
        info.delay += spec.crop * S
    elif k is Kind.CROP_TAIL:
        if spec.extra.get("length_of"):
            _check_length_slice(node, spec, next(a for a in node.all_input_nodes if infos[a.name] is src), infos)
        # Hold back only the dropped frames that forward calls could otherwise emit: those that arrive only at flush
        # (a padded conv's right padding, say) are dropped there. conv(x, padding=p)[..., :-p] holds nothing.
        spec.extra["hold"] = max(0, spec.crop - src.spec.extra.get("flush_lb", 0)) if len(ins) == 1 else spec.crop
        info.S, info.a, info.b = S, a, b
        info.delay += spec.extra["hold"] * S   # the held frames are not read, so `b` does not see them
    elif k in (Kind.RNN, Kind.SCAN):      # every frame so far feeds frame j: `a` is unbounded, the lookahead is the input's
        info.S, info.a, info.b = S, NEG_INF, b
    else:
        raise UnsupportedOpError(node.name, f"no receptive-field rule for kind {k}")


# --------------------------------------------------------------------------------------
# pass 2: counts and states
# --------------------------------------------------------------------------------------


def _state_shape(shape: tuple, time_dim: Optional[int], batch_dim: Optional[int], batch: Optional[int] = None) -> tuple:
    """'T' for the time entry, 'B' for the batch entry -- or 'B*k' when the batch is merged with a k-sized dim
    (the (B*F, T, C) input of a per-frequency RNN), which holds k rows per batch item."""
    out = []
    for i, d in enumerate(shape):
        if i == time_dim:
            out.append("T")
        elif batch_dim is not None and i == batch_dim:
            k = int(d) // batch if batch and int(d) % batch == 0 else 1
            out.append("B" if k == 1 else f"B*{k}")
        else:
            out.append(int(d))
    return tuple(out)


def _frame_numel(shape: tuple, time_dim: int) -> int:
    n = 1
    for i, d in enumerate(shape):
        if i != time_dim:
            n *= int(d)
    return n


def _mk_state(name, owner, role, shape, time_dim, batch_dim, dtype, frames: np.ndarray, init_frames: int,
              init_value: float, T_steady: int, frame_numel: int, batch: Optional[int] = None) -> StateSpec:
    return StateSpec(name=name, owner=owner, role=role, time_dim=time_dim,
                     shape=_state_shape(shape, time_dim, batch_dim, batch), dtype=dtype,
                     init_frames=int(init_frames), init_value=init_value,
                     steady_frames=int(frames[T_steady]), max_frames=int(frames.max()), frame_numel=frame_numel)


def _pass_counts(node: Node, info: NodeInfo, infos: dict, T: np.ndarray, T_steady: int, states: list,
                 batch: Optional[int] = None) -> None:
    spec = info.spec
    k = spec.kind
    if k is Kind.CONST or spec.extra.get("output"):
        return
    if spec.extra.get("placeholder"):
        info.counts = T.copy()
        return
    ins = _time_inputs(node, infos)
    if not ins:
        return
    src, src_t = ins[0]
    N_in = src.counts
    idx = len(states)
    sname = lambda role, extra="": f"s{idx + len([s for s in states if s.owner == node.name])}_{node.name}_{role}{extra}"

    if k in (Kind.POINTWISE, Kind.LAYOUT):
        info.counts = N_in.copy()
    elif k is Kind.SYNC:
        N = np.minimum.reduce([i.counts for i, _ in ins])
        info.counts = N
        for i, t in ins:
            surplus = i.counts - N
            info.sync_surplus[i.name] = surplus
            if surplus.max() > 0:
                if spec.extra.get("folded"):
                    raise UnsupportedOpError(node.name, f"inputs arrive at different lags while their time axis is folded "
                                                        f"into the batch dim ('{i.name}'); a delay line needs time on its own dim")
                info.needs_sync = True
                states.append(_mk_state(sname("sync", f"_{i.name}"), node.name, "sync", i.shape, t, i.batch_dim, i.dtype,
                                        surplus, 0, 0.0, T_steady, _frame_numel(i.shape, t), batch=batch))
    elif k is Kind.WINDOW:
        N = np.maximum(0, (spec.pl + N_in - spec.k_fwd) // spec.s + 1)
        info.counts = N
        frames = spec.pl + N_in - spec.s * N
        states.append(_mk_state(sname("fifo"), node.name, "fifo", src.shape, src_t, src.batch_dim, src.dtype,
                                frames, spec.pl, spec.pad_value, T_steady, _frame_numel(src.shape, src_t), batch=batch))
    elif k is Kind.CONVT:
        tau, D, h = _convt_consts(spec)
        N1 = spec.s * N_in
        N2 = np.maximum(0, N1 - spec.p)
        N = np.maximum(0, N2 - h)
        info.counts = N
        out_t = spec.out_time_dim
        out_shape = info.shape
        # tail: fixed tau frames of the (bias-free) output
        states.append(_mk_state(sname("tail"), node.name, "tail", out_shape, out_t, info.batch_dim, info.dtype,
                                np.full_like(T, tau), tau, 0.0, T_steady, _frame_numel(out_shape, out_t), batch=batch))
        if spec.p > 0:
            states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                    np.maximum(0, spec.p - N1), spec.p, 0.0, T_steady, 1, batch=batch))
        if h > 0:
            states.append(_mk_state(sname("hold"), node.name, "hold", out_shape, out_t, info.batch_dim, info.dtype,
                                    np.minimum(N2, h), 0, 0.0, T_steady, _frame_numel(out_shape, out_t), batch=batch))
    elif k is Kind.UPSAMPLE:
        info.counts = spec.f * N_in
    elif k is Kind.CROP_HEAD:
        info.counts = np.maximum(0, N_in - spec.crop)
        states.append(_mk_state(sname("drop"), node.name, "drop", ("T",), 0, None, torch.int8,
                                np.maximum(0, spec.crop - N_in), spec.crop, 0.0, T_steady, 1, batch=batch))
    elif k is Kind.CROP_TAIL:
        hold = spec.extra["hold"]
        info.counts = np.maximum(0, N_in - hold)
        if hold > 0:
            states.append(_mk_state(sname("hold"), node.name, "hold", src.shape, src_t, src.batch_dim, src.dtype,
                                    np.minimum(N_in, hold), 0, 0.0, T_steady, _frame_numel(src.shape, src_t), batch=batch))
    elif k is Kind.SCAN:
        info.counts = N_in.copy()
        # the accumulator: the last output frame, one frame that starts at zero and is always one frame long
        states.append(_mk_state(sname("acc"), node.name, "acc", info.shape, spec.out_time_dim, info.batch_dim, info.dtype,
                                np.full_like(T, 1), 1, 0.0, T_steady, _frame_numel(info.shape, spec.out_time_dim), batch=batch))
    elif k is Kind.RNN:
        info.counts = N_in.copy()
        # hidden state(s): shape from the module's second output
        runs = spec.extra["runs"]
        if spec.extra.get("flat_outputs"):       # ATen: (out, h[, c]) instead of (out, h | (h, c))
            h_shape, h_dtype = runs.base[1:], runs.dtype[1:]
            h_bdim = runs.batch_dim[1:] if isinstance(runs.batch_dim, tuple) else None
            if len(h_shape) == 1:
                h_shape, h_dtype, h_bdim = h_shape[0], h_dtype[0], (h_bdim[0] if h_bdim else None)
        else:
            h_shape = runs.base[1]
            h_dtype = runs.dtype[1]
            h_bdim = runs.batch_dim[1] if isinstance(runs.batch_dim, tuple) else None
        if (spec.recipe_args or {}).get("lstm"):
            for i, role in enumerate(("h", "c")):
                st = StateSpec(name=sname(role), owner=node.name, role=role, time_dim=None,
                               shape=_state_shape(h_shape[i], None, h_bdim[i] if isinstance(h_bdim, tuple) else None, batch),
                               dtype=h_dtype[i], frame_numel=0)
                st.init_tensor = _rnn_h0(spec, i)
                states.append(st)
        else:
            st = StateSpec(name=sname("h"), owner=node.name, role="h", time_dim=None,
                           shape=_state_shape(h_shape, None, h_bdim, batch), dtype=h_dtype, frame_numel=0)
            st.init_tensor = _rnn_h0(spec, None)
            states.append(st)
    else:
        raise UnsupportedOpError(node.name, f"no count rule for kind {k}")
    info.states = [s for s in states if s.owner == node.name]


def _rnn_h0(spec: TemporalSpec, which: Optional[int]):
    h0 = spec.extra.get("h0")
    if h0 is None:
        return None
    val = spec.extra.get("h0_value")
    if val is None:
        return None
    return val[which] if which is not None else val


# --------------------------------------------------------------------------------------
# entry
# --------------------------------------------------------------------------------------


def _assign_int_states(gm, nodes: dict, infos: dict, states: list) -> list:
    """Hold integer frames in the states whose input comes straight out of a dequantize.

    A FIFO (WINDOW), a delay line (SYNC) or a crop hold (CROP_TAIL) only stores and
    re-emits input frames, and a dequantize with constant qparams is elementwise, so the
    state can hold the dequantize's integer input and the builder decodes after the concat
    -- the op downstream sees the same values bit for bit, from a buffer a quarter the
    size. The padding value must have an exact integer form (`Decoder.encode`); when it has
    not, the state stays float. Returns the (node, qparam) tensors those integers came from. CONVT tails / holds accumulate outputs and RNN states are
    hidden values, so neither is an input frame.
    """
    from .registry.handlers.quant import decoder_of

    baked = []
    for st in states:
        node = nodes[st.owner]
        spec = infos[st.owner].spec
        if st.role == "fifo" and spec.kind is Kind.WINDOW:
            src = nodes[_time_inputs(node, infos)[0][0].name]
            pad = spec.pad_value
        elif st.role == "hold" and spec.kind is Kind.CROP_TAIL:
            src = nodes[_time_inputs(node, infos)[0][0].name]
            pad = 0.0
        elif st.role == "sync":
            src = nodes[st.name.split(f"_{st.owner}_sync_", 1)[1]]
            pad = 0.0
        else:
            continue
        dec = decoder_of(src, infos, gm)
        init = dec.encode(pad) if dec is not None else None
        if init is None:
            continue
        st.dtype = dec.dtype
        st.init_value = init
        baked += [(dec.node.name, getattr_recursive(gm, a.target)) for a in dec.node.all_input_nodes
                  if a is not dec.q and a.op == "get_attr"]
        if st.role == "sync":
            spec.extra.setdefault("int_state", {})[src.name] = dec
        else:
            spec.extra["int_state"] = dec
    return baked


def analyze(gm, infos: dict, hop: Optional[int] = None, time_dim: int = -1, int_state: bool = True) -> Analysis:
    order = [n.name for n in gm.graph.nodes]
    nodes = {n.name: n for n in gm.graph.nodes}
    input_name = next(n for n in order if infos[n].spec.extra.get("placeholder"))
    output_node = next(n for n in order if nodes[n].op == "output")

    # resolve RNN constant h0 values
    for name in order:
        spec = infos[name].spec
        if spec.kind is Kind.RNN and spec.extra.get("h0") is not None:
            from torch.utils._pytree import tree_map
            spec.extra["h0_value"] = tree_map(lambda n: getattr_recursive(gm, n.target), spec.extra["h0"])     # live

    for name in order:
        _pass_rf(nodes[name], infos[name], infos)

    # min hop
    H = 1
    for name in order:
        S = infos[name].S
        if S is not None:
            H = _lcm(H, S.numerator)
    if hop is None:
        hop = H
    if hop % H != 0:
        import warnings
        warnings.warn(f"hop={hop} is not a multiple of the minimal hop {H}: per-call shapes will not be constant")

    # output summary
    out_infos = []
    for info, _ in _time_inputs(nodes[output_node], infos):
        out_infos.append(info)
    # How long the frame-count simulation below must run. A count rule is affine in its input count, up to a
    # floor of period H, except where its max(0, .) clamps; N(T) >= (T - d)/S puts every clamp of a node
    # before its delay d. So from T_warm on all counts and state sizes repeat every H, and what holds up to
    # T_warm + H holds for every T. Taken over every node, not just the outputs, because d shrinks across a
    # window whose left padding exceeds `k_fwd - 1`. The receptive field cannot stand in for d: a shift
    # cancels in b - a, and `b` does not see held frames. It is only a floor here, which keeps the phase
    # the steady sizes are sampled at when the hop is not a multiple of H.
    T_warm = math.ceil(max([i.delay for i in infos.values() if i.delay is not None] + [0]))
    spans = [float(i.b - i.a) if i.a != NEG_INF else float(i.b)
             for i in infos.values() if i.a is not None and i.b is not None]
    span = max(spans + [0.0])
    T_max = int(max(T_warm + H + hop, 4 * hop, 2 * math.ceil(span) + 2 * hop, 64))
    T_max = ((T_max + hop - 1) // hop) * hop
    T_steady = T_max
    T = np.arange(T_max + 1, dtype=np.int64)

    x_shape = infos[input_name].shape
    bdim = infos[input_name].batch_dim
    batch = None if bdim is None else int(x_shape[bdim])
    states: list = []
    for name in order:
        _pass_counts(nodes[name], infos[name], infos, T, T_steady, states, batch)
    baked = _assign_int_states(gm, nodes, infos, states) if int_state else []

    for name in order:
        info = infos[name]
        if info.S is not None:
            ins = _time_inputs(nodes[name], infos)
            info.in_frames_per_call = (hop / ins[0][0].S) if ins else Fraction(hop)
            info.out_frames_per_call = hop / info.S

    for st in states:
        st.example_batch = batch
    an = Analysis(infos=infos, order=order, input_name=input_name, output_node=output_node, min_hop=H, hop=hop,
                  T_warm=T_warm, T_max=T_max, state_specs=states, output_infos=out_infos, example_batch=batch, baked=baked)
    return an


def getattr_recursive(obj, target: str):
    for a in target.split("."):
        obj = getattr(obj, a)
    return obj
