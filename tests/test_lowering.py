"""Lowering the steady graph to an integer backend: ExecuTorch + XNNPACK.

Needs the `executorch` extra (and torchao); skipped without them. The claim checked is the
strong one: once the eager warm-up has left the receptive field, every frame computed by
XNNPACK's integer kernels equals the same frame of the *offline* quantized model lowered to
the same backend, bit for bit.
"""
import copy
import math

import pytest
import torch

pytestmark = pytest.mark.slow   # ~150 s, the largest share of the full suite

pytest.importorskip("torchao")
pytest.importorskip("executorch")

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner  # noqa: E402
from executorch.exir import to_edge_transform_and_lower  # noqa: E402
from executorch.runtime import Runtime  # noqa: E402

from streamization import rnn_ops_to_aten, streamize  # noqa: E402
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
    _, offline = _lower(torch.export.export(rnn_ops_to_aten(copy.deepcopy(q)), (xx,)))   # ExecuTorch knows aten.gru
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


@pytest.mark.parametrize("name, subpixel", [("conv_causal_tcn", False), ("residual_causal_and_noncausal", False),
                                           ("crnn", False), ("convt_basic", True)],
                         ids=lambda v: v if isinstance(v, str) else ("subpixel" if v else ""))
def test_static_warmup_on_xnnpack_equals_lowered_offline_from_the_first_frame(name, subpixel):
    """With the warm-up calls lowered too (export_steady(static_warmup=True)), every call of the stream is XNNPACK's:
    the stream equals the offline model on XNNPACK from its first output frame -- no eager q/dq frames, which an
    RNN would otherwise carry indefinitely."""
    entry, q, x = quantized(name, subpixel=subpixel)
    res = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim)
    st = res.export_steady(4 * res.min_hop, static_warmup=True)
    _, program = _lower(st.export())
    warm = [_lower(w.export())[1] for w in st.warmup]

    t = entry.time_dim
    shape = list(x.shape)
    shape[t] = (st.warmup_calls + 10) * st.hop
    xx = torch.randn(shape, generator=torch.Generator().manual_seed(2))
    _, offline = _lower(torch.export.export(rnn_ops_to_aten(copy.deepcopy(q)), (xx,)))
    y_off = offline(xx)[0]

    run = SteadyRunner(res, st, program=program, warmup_programs=warm)
    t_out = res.output_time_dims
    y = torch.cat([run.feed(c) for c in torch.split(xx, st.hop, dim=t)], dim=t_out)
    n = y.shape[t_out]
    assert n > 0 and torch.equal(y, y_off.narrow(t_out, 0, n))


class _EncDec(torch.nn.Module):
    """conv down, two transposed convs up (one with k not a multiple of s), relu between."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.e = nn.Conv1d(8, 16, 4, stride=2, padding=1)
        self.d1 = nn.ConvTranspose1d(16, 16, 4, stride=2, padding=1)
        self.d2 = nn.ConvTranspose1d(16, 8, 3, stride=2, padding=1, output_padding=1)

    def forward(self, x):
        return self.d2(torch.relu(self.d1(torch.relu(self.e(x)))))


@pytest.mark.parametrize("per_channel", [False, True], ids=["per_tensor", "per_channel"])
def test_subpixel_after_convert_equals_the_original_on_xnnpack(per_channel):
    """Rewritten after convert_pt2e, the model does the transposed convs' integer arithmetic: on XNNPACK it equals
    the ORIGINAL quantized model (dq -> convT -> q) bit for bit, offline and -- after warm-up -- streamed."""
    import warnings
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (XNNPACKQuantizer,
                                                                         get_symmetric_quantization_config)
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    from streamization import export_for_streaming
    from streamization.rewrite import SubpixelCostWarning, subpixel_convtranspose

    torch.manual_seed(0)
    x = torch.randn(2, 8, 32)
    p = prepare_pt2e(export_for_streaming(_EncDec().eval(), x),
                     XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=per_channel)))
    for _ in range(4):
        p(torch.randn_like(x))
    q = convert_pt2e(p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SubpixelCostWarning)      # d2 has k=3, s=2
        q2 = subpixel_convtranspose(q)

    xx = torch.randn(2, 8, 64)
    _, original = _lower(torch.export.export(q, (xx,)))
    _, rewritten = _lower(torch.export.export(q2, (xx,)))
    assert torch.equal(original(xx)[0], rewritten(xx)[0])

    res = streamize(q2, x)
    st = res.export_steady(4 * res.min_hop)
    _, program = _lower(st.export())
    out = res.analysis.analysis.output_infos[0]
    rf = math.ceil(out.rf)
    xs = torch.randn(2, 8, (st.warmup_calls + 10 + -(-rf // st.hop)) * st.hop)
    y_off = original(xs)[0] if xs.shape == xx.shape else _lower(torch.export.export(q, (xs,)))[1](xs)[0]
    run = SteadyRunner(res, st, program=program)
    outs = [run.feed(c) for c in torch.split(xs, st.hop, dim=-1)]
    y = torch.cat(outs, dim=-1)
    first = sum(o.shape[-1] for o in outs[:st.warmup_calls]) + math.ceil(rf / out.S)
    n = y.shape[-1] - first
    assert n > 0 and torch.equal(y.narrow(-1, first, n), y_off.narrow(-1, first, n))
