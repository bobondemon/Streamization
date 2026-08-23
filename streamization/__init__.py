"""streamization: turn an offline torch.fx.GraphModule into a streaming one."""
from __future__ import annotations

from typing import Optional

import torch
import torch.fx as fx
from torch.fx import Node
from torch.utils._pytree import tree_map

from .errors import AlignmentError, AxisTrackingError, StreamizationError, UnsupportedOpError
from .temporal import Kind, NodeInfo, StateSpec, StreamizeResult, TemporalSpec


def streamize(model, example_input, time_dim: int = -1, hop: Optional[int] = None, batch_dim: Optional[int] = 0,
              length_step: Optional[int] = None) -> StreamizeResult:
    """Analyse `model` (nn.Module or fx.GraphModule) and build its streaming / flush GraphModules.

    `length_step`: the time-axis analysis runs the model at a second sequence length (default 2L, then a search);
    models that only accept lengths L0 + k*P (valid convs + skip connections) should pass their period P.
    """
    from .analysis import analyze
    from .axis import classify_graph
    from .builder import build_graphs
    from .report import Report

    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
    infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)
    an = analyze(gm, infos, hop=hop, time_dim=time_dim)
    fwd, fls = build_graphs(gm, an)
    x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
    t = time_dim + x.dim() if time_dim < 0 else time_dim
    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    out_tds = tree_map(lambda n: infos[n.name].out_time_dim if isinstance(n, Node) else None, out_node.args[0])
    res = StreamizeResult(forward_gm=fwd, flush_gm=fls, state_specs=an.state_specs, hop=an.hop, min_hop=an.min_hop,
                          analysis=None, example_batch=an.example_batch, time_dim=t)
    res.input_shape = tuple(x.shape)
    res.input_dtype = x.dtype
    res.batch_dim = infos[an.input_name].batch_dim
    res.output_time_dims = out_tds
    res.analysis = Report.from_analysis(an, res)
    return res


__all__ = [
    "streamize", "AlignmentError", "AxisTrackingError", "StreamizationError", "UnsupportedOpError",
    "Kind", "NodeInfo", "StateSpec", "StreamizeResult", "TemporalSpec",
]
