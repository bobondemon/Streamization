"""The RNN family: nn.RNN / GRU / LSTM (unidirectional, hidden state carried)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.fx import Node
from torch.utils._pytree import tree_flatten

from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import const_spec, single_time_input, tensor_rank


def _rnn_module(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    rank = tensor_rank(ctx.in_shape(a))
    if ctx.info(a).spec.extra.get("folded"):
        return _framewise_rnn(ctx, m, t, rank)
    if m.bidirectional:
        raise ctx.err("bidirectional RNN is not streamable")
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
                        recipe_args={"type": "rnn", "target": ctx.node.target, "lstm": is_lstm})
    spec.extra["outputs"] = [t, (None, None) if is_lstm else None]
    spec.extra["final_state_outputs"] = True
    spec.extra["h0"] = h0_attr
    return spec


def _framewise_rnn(ctx: NodeCtx, m: nn.RNNBase, t: int, rank) -> TemporalSpec:
    """An RNN whose *batch* dim holds the time axis folded into it (handlers/shape.py `_fold_spec`).

    Every row is one frame and the recurrence runs over another axis (frequency, in the intra-frame path of a
    dual-path model), so the op is pointwise in time -- bidirectional or not -- and carries no state.
    """
    batch_pos = (0 if m.batch_first else 1) if rank == 3 else None
    if t != batch_pos:
        raise ctx.err("RNN runs along a time axis that is folded into the batch dim")
    if ctx.arg(1, "hx", None) is not None:
        raise ctx.err("an RNN over frames folded into the batch dim takes no initial state (one per frame)")
    spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"folded": True})
    spec.extra["outputs"] = [t, (1, 1) if isinstance(m, nn.LSTM) else 1]   # h_n: (layers*dirs, B*T, H)
    return spec


_ZERO_FACTORIES = ("zeros", "zeros_like", "new_zeros")


def _is_zero_state(v) -> bool:
    """An h0 built by `aten.zeros(...)` -- what torch.export writes for an omitted hx."""
    return isinstance(v, Node) and v.op == "call_function" and \
        getattr(v.target, "__name__", "").split(".")[0] in _ZERO_FACTORIES


def _rnn_fn(lstm: bool):
    """aten.lstm.input / gru.input / rnn_tanh.input / rnn_relu.input, the export form of nn.RNNBase -- and
    the streamization:: ops with the same schema that `export_for_streaming` writes instead (rnn_ops.py).

    Args: (input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first),
    where `hx` is a list [h0, c0] for the LSTM. The outputs are flat -- (out, h, c) -- rather
    than the module's (out, (h, c)), so the spec says so with `flat_outputs`.
    """
    def h(ctx: NodeCtx) -> TemporalSpec:
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        if ctx.node.args[0] is not a:
            raise ctx.err("time axis must be on the RNN input")
        hx = ctx.arg(1)
        batch_first, bidirectional, train = ctx.arg(8), ctx.arg(7), ctx.arg(6)
        if ctx.info(a).spec.extra.get("folded"):
            leaves = list(hx) if isinstance(hx, (tuple, list)) else [hx]
            if not all(_is_zero_state(l) for l in leaves):
                raise ctx.err("an RNN over frames folded into the batch dim takes no initial state (one per frame)")
            if t != (0 if batch_first else 1):
                raise ctx.err("RNN runs along a time axis that is folded into the batch dim")
            spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"folded": True})
            spec.extra["outputs"] = [t, 1, 1] if lstm else [t, 1]      # flat (out, h[, c]); h: (layers*dirs, B*T, H)
            # the zeros are sized by the folded length as export wrote it -- from the graph input, which a delayed
            # stream does not share with this op's input; the builder re-sizes them from the input it gets
            spec.extra["resize_h0"] = [l.name for l in leaves]
            return spec
        if bidirectional:
            raise ctx.err("bidirectional RNN is not streamable")
        if train and ctx.arg(5):
            raise ctx.err("RNN dropout in training mode is not supported; call .eval() before export")
        expected_t = 1 if batch_first else 0
        if t != expected_t:
            raise ctx.err(f"RNN expects time axis {expected_t} (batch_first={batch_first}), got {t}")
        leaves = list(hx) if isinstance(hx, (tuple, list)) else [hx]
        if all(_is_zero_state(l) for l in leaves):
            h0_attr = None
        elif all(isinstance(l, Node) and l.op == "get_attr" for l in leaves):
            h0_attr = hx
        else:
            raise ctx.err("RNN initial state must be zeros or a constant attribute")
        spec = TemporalSpec(Kind.RNN, time_dim=t, batch_first=batch_first, out_time_dim=t,
                            recipe_args={"type": "rnn", "target": ctx.node.target, "lstm": lstm, "fn": ctx.node.target})
        spec.extra["outputs"] = [t, None, None] if lstm else [t, None]
        spec.extra["flat_outputs"] = True
        spec.extra["final_state_outputs"] = True
        spec.extra["h0"] = h0_attr
        return spec
    return h


_ATEN_RNNS = None


def framewise_zero_h0(node: Node) -> bool:
    """A zeros(...) that only feeds ATen RNNs as their initial state -- what torch.export writes for an omitted
    `hx`. When the RNN runs over frames folded into its batch dim the zeros are sized by the chunk length, and
    that is fine: `_rnn_fn` streams such an RNN frame-wise (or rejects it), and the copy re-sizes per call."""
    global _ATEN_RNNS
    if _ATEN_RNNS is None:
        from ...rnn_ops import OPAQUE_RNN_OPS
        aten = torch.ops.aten
        _ATEN_RNNS = {aten.lstm.input, aten.gru.input, aten.rnn_tanh.input, aten.rnn_relu.input} | OPAQUE_RNN_OPS
    if not _is_zero_state(node) or not node.users:
        return False
    for u in node.users:
        hx = u.args[1] if u.op == "call_function" and u.target in _ATEN_RNNS and len(u.args) > 1 else None
        if not (hx is node or (isinstance(hx, (tuple, list)) and node in hx)):
            return False
    return True


def install(reg) -> None:
    """Register the RNN family: nn.RNNBase (RNN, GRU and LSTM) and its ATen ops."""
    reg.module(nn.RNNBase, _rnn_module)
    aten = torch.ops.aten
    reg.function(aten.lstm.input, _rnn_fn(True))
    for packet in (aten.gru, aten.rnn_tanh, aten.rnn_relu):
        reg.function(packet.input, _rnn_fn(False))
    from ...rnn_ops import LSTM_OPS, OPAQUE_RNN_OPS       # what export_for_streaming exports them as: same schema
    for op in OPAQUE_RNN_OPS:
        reg.function(op, _rnn_fn(op in LSTM_OPS))
