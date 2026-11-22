"""streamization: turn an offline torch.fx.GraphModule into a streaming one."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.fx as fx
from torch.fx import Node
from torch.utils._pytree import tree_map

from .export import export_for_streaming
from .rnn_ops import rnn_ops_to_aten
from .errors import AlignmentError, AxisTrackingError, StreamizationError, UnsupportedOpError
from .ops.layers import CumulativeLayerNorm, CumulativeMean, ExponentialMovingAverage, SlidingWindowStat
from .ops import WindowAttention, linear_scan, window_attention
from .temporal import Kind, NodeInfo, StateSpec, StreamizeResult, TemporalSpec


def streamize(model, example_input, time_dim: int = -1, hop: Optional[int] = None, batch_dim: Optional[int] = 0,
              length_step: Optional[int] = None, int_state: bool = True,
              subpixel_convtranspose: Optional[bool] = None) -> StreamizeResult:
    """Analyse `model` and build its streaming / flush GraphModules.

    `model` is an nn.Module (symbolically traced), an fx.GraphModule, or a torch.export
    `ExportedProgram` / `ep.module()` graph -- including one quantized by PT2E
    (`prepare_pt2e` / `convert_pt2e`); see `export_for_streaming`.

    In-place writes stream exactly or are refused (`streamization.inplace`). Pass the nn.Module when it has `+=`
    on tensors: a graph traced by `fx.symbolic_trace` no longer says that those were writes.

    `length_step`: the time-axis analysis runs the model at a second sequence length (default 2L, then a search);
    models that only accept lengths L0 + k*P (valid convs + skip connections) should pass their period P.

    `int_state`: in a quantized graph, a FIFO / delay line whose input is a `dequantize` holds the
    dequantize's integer input and decodes after the concat -- the same values bit for bit, a
    quarter of the bytes for int8, and the dequantize stays adjacent to the op it feeds.

    `subpixel_convtranspose`: stream transposed convs in their sub-pixel form
    (`streamization.rewrite`) instead of as an overlap-add into a float tail. The default
    (None) does it for the *quantized* ones of a convert_pt2e graph -- same int8 weights, same
    scales, the same integer arithmetic, but fusable by a backend and with an int8 state --
    and leaves float ones as they are. True rewrites every transposed conv; False none.
    """
    from .analysis import analyze
    from .axis import classify_graph
    from .builder import build_graphs
    from .export import exported_module, normalize_exported
    from .inplace import out_of_place
    from .report import Report
    from .sdpa_rewrite import banded_sdpa_as_window
    from .tracing import symbolic_trace

    if isinstance(model, torch.export.ExportedProgram):
        model = exported_module(model)
    given = model if isinstance(model, fx.GraphModule) else symbolic_trace(model)
    stripped = normalize_exported(given, prune=False)
    # the probes run the model, which may write into its input
    example_input = tree_map(lambda v: v.detach().clone() if isinstance(v, torch.Tensor) else v, example_input)
    gm = out_of_place(stripped, example_input, time_dim, batch_dim, length_step)
    if stripped is not given:         # export's dead nodes; only now, as an unused in-place write looks dead before
        gm.graph.eliminate_dead_code()
        gm.recompile()
    with _buffers_preserved(gm):      # the mask sub-graphs run at probe lengths
        gm = banded_sdpa_as_window(gm, example_input, time_dim)
    if subpixel_convtranspose is not False:
        from .rewrite import subpixel_convtranspose as subpixel
        gm = subpixel(gm, only_quantized=subpixel_convtranspose is None)
    with _buffers_preserved(gm):      # the shape probes run the graph: keep observers / running stats as they were
        infos = classify_graph(gm, example_input, time_dim, batch_dim, length_step)
        an = analyze(gm, infos, hop=hop, time_dim=time_dim, int_state=int_state)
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
    with _buffers_preserved(gm):
        res.analysis = Report.from_analysis(an, res)
    return res


@contextmanager
def _buffers_preserved(gm: torch.nn.Module):
    """Restore every buffer of `gm` on exit.

    Analysis runs the model several times (three shape probes, the working-buffer
    measurement). A PT2E observer records min/max on every call, so without this a
    prepared graph would be calibrated on the probe inputs before the user feeds it a frame.
    """
    saved = [(m, name, b) for m in gm.modules() for name, b in m._buffers.items() if b is not None]
    saved = [(m, name, b.detach().clone()) for m, name, b in saved]
    try:
        yield
    finally:
        for m, name, b in saved:
            m._buffers[name] = b


__all__ = [
    "streamize", "export_for_streaming", "rnn_ops_to_aten", "AlignmentError", "AxisTrackingError", "StreamizationError", "UnsupportedOpError",
    "Kind", "NodeInfo", "StateSpec", "StreamizeResult", "TemporalSpec", "CumulativeMean", "CumulativeLayerNorm", "WindowAttention", "window_attention",
    "ExponentialMovingAverage", "SlidingWindowStat", "linear_scan",
]
