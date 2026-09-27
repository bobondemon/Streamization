"""Lowering the steady graph to an integer backend: ExecuTorch + XNNPACK.

Needs the `executorch` extra (and torchao); skipped without them. The claim checked is the
strong one: once the eager warm-up has left the receptive field, every frame computed by
XNNPACK's integer kernels equals the same frame of the *offline* quantized model lowered to
the same backend, bit for bit.
"""
import math

import pytest
import torch

pytest.importorskip("torchao")
pytest.importorskip("executorch")

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner  # noqa: E402
from executorch.exir import to_edge_transform_and_lower  # noqa: E402
from executorch.runtime import Runtime  # noqa: E402

from streamization import streamize  # noqa: E402
from streamization.runner import SteadyRunner  # noqa: E402
from test_steady import quantized  # noqa: E402

_KEEP = []                              # a loaded Method must not outlive its Program


def _lower(ep):
    lowered = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    program = Runtime.get().load_program(lowered.to_executorch().buffer)
    method = program.load_method("forward")
    _KEEP.append((program, method))
    return lowered, lambda *args: tuple(method.execute([a.contiguous() for a in args]))


# Left out because XNNPACK / ExecuTorch fail on their *offline* graphs already:
# tasnet_like_separator ("Attempting to convert non-NHWC compatible node to NHWC") and
# unet_convt (the lowered program fails to load: "Failed to load method forward, error 0x1").
@pytest.mark.parametrize("name, subpixel", [
    ("conv_causal_tcn", False), ("residual_causal_and_noncausal", False), ("conv_pool_downsample", False),
    ("wavenet_gated", False), ("crnn", False),
    # encoder-decoders, their transposed convs rewritten to sub-pixel form before quantization
    ("convt_basic", True), ("convt_big_padding", True), ("convt_dilated_groups", True), ("convt2d_time_w", True),
    ("convt2d_time_h", True),
    ("autoencoder_pool_convt", True)],
    ids=lambda v: v if isinstance(v, str) else ("subpixel" if v else ""))
def test_lowered_stream_equals_lowered_offline(name, subpixel):
    entry, q, x = quantized(name, subpixel=subpixel)
    res = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim)
    st = res.export_steady(4 * res.min_hop)
    lowered, program = _lower(st.export())

    # every conv of the steady graph is inside an XNNPACK delegate
    outside = [str(n.target) for n in lowered.exported_program().graph_module.graph.nodes
               if n.op == "call_function" and "conv" in str(n.target)]
    assert not outside, outside

    t = entry.time_dim
    out = res.analysis.analysis.output_infos[0]
    rf = math.ceil(out.rf) if math.isfinite(out.rf) else 0
    shape = list(x.shape)
    shape[t] = (st.warmup_calls + 10 + -(-rf // st.hop)) * st.hop   # warm-up, one receptive field, then 10 calls
    xx = torch.randn(shape, generator=torch.Generator().manual_seed(2))
    _, offline = _lower(torch.export.export(q, (xx,)))
    y_off = offline(xx)[0]

    run = SteadyRunner(res, st, program=program)
    outs = [run.feed(c) for c in torch.split(xx, st.hop, dim=t)]
    t_out = res.output_time_dims
    y = torch.cat(outs, dim=t_out)
    # The warm-up calls run eagerly on the q/dq graph, whose rounding may differ from XNNPACK's by one
    # step, and the FIFOs carry those frames for one receptive field (in output frames). From then on
    # every frame comes from XNNPACK frames only: the offline model's integer arithmetic, exactly.
    warm = sum(o.shape[t_out] for o in outs[:st.warmup_calls])
    first = warm + math.ceil(rf / out.S)
    n = y.shape[t_out] - first
    assert n >= 10 * (st.hop / out.S)             # ten calls' worth of output frames are compared
    assert torch.equal(y.narrow(t_out, first, n), y_off.narrow(t_out, first, n))
