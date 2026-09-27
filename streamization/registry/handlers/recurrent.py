"""The RNN family: nn.RNN / GRU / LSTM (unidirectional, hidden state carried)."""
from __future__ import annotations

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
    if m.bidirectional:
        raise ctx.err("bidirectional RNN is not streamable")
    rank = tensor_rank(ctx.in_shape(a))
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


def install(reg) -> None:
    """Register the RNN family. The single nn.RNNBase entry covers RNN, GRU and LSTM."""
    reg.module(nn.RNNBase, _rnn_module)
