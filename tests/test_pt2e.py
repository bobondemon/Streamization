"""PT2E quantization end to end: export -> prepare_pt2e -> calibrate -> convert_pt2e -> streamize.

Needs torchao (`uv pip install -e ".[pt2e]"`); skipped without it. The reference is the
*quantized* offline model: streaming must reproduce it, rounding included.
"""
import pytest
import torch

pytest.importorskip("torchao")

from torchao.quantization.pt2e.observer import (HistogramObserver, MovingAverageMinMaxObserver,  # noqa: E402
                                                PerChannelMinMaxObserver)
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e  # noqa: E402

from conftest import assert_streams_equal  # noqa: E402
from model_zoo import ZOO, by_name  # noqa: E402
from pt2e_quantizer import StaticInt8Quantizer  # noqa: E402
from streamization import StreamizationError, UnsupportedOpError, export_for_streaming, streamize
from streamization.runner import verify_equivalence  # noqa: E402
from test_export import _EXPORT_BAKES_LENGTH  # noqa: E402

_ENTRIES = [e for e in ZOO if e.expect_error is None and not e.tags & {"pretrained", "no_export", "no_pt2e"} and e.name not in _EXPORT_BAKES_LENGTH]


def _prepared(entry, quantizer=None, batch=None):
    m = entry.build()
    x = entry.example_input()
    if batch is not None and entry.batch_dim is not None:
        x = torch.randn(*[batch if i == entry.batch_dim % x.dim() else s for i, s in enumerate(x.shape)])
    gm = export_for_streaming(m, x, entry.time_dim, entry.batch_dim)
    return prepare_pt2e(gm, quantizer or StaticInt8Quantizer()), x


def _calibration(x, n=3):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(x.shape, generator=g) for _ in range(n)]


def _same_stream(a, b, x, hop) -> bool:
    from torch.utils._pytree import tree_flatten
    ya, yb = tree_flatten(a.runner().run(x, hop=hop))[0], tree_flatten(b.runner().run(x, hop=hop))[0]
    return len(ya) == len(yb) and all(torch.equal(u, v) for u, v in zip(ya, yb))


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e.name)
def test_quantized_zoo_model_streams_exactly(entry):
    p, x = _prepared(entry, StaticInt8Quantizer(backend_like=True))
    for xi in _calibration(x):
        p(xi)
    q = convert_pt2e(p)
    res, err = assert_streams_equal(q, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                    length_step=entry.length_step, n_random=1, gm=q, dtype=None)
    assert err < 1e-5, err
    # integer state changes where frames are stored, never what the ops see
    flt = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim, length_step=entry.length_step, int_state=False)
    for hop in (entry.hops or [1, res.min_hop])[:2]:
        assert _same_stream(res, flt, x, hop)


@pytest.mark.parametrize("name", ["residual_causal_and_noncausal", "conv_pool_downsample", "layout_crop_head_and_tail_chain"])
def test_integer_state_holds_the_dequantize_input(name):
    """With a backend-like quantizer every FIFO / delay line / crop hold is int8, a quarter of the float bytes,
    and each conv / pool in the streaming graph reads straight from a dequantize."""
    entry = by_name(name)
    p, x = _prepared(entry, StaticInt8Quantizer(backend_like=True))
    p(x)
    q = convert_pt2e(p)
    res = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim)
    flt = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim, int_state=False)
    nodes = {n.name: n for n in q.graph.nodes}
    infos = res.analysis.analysis.infos

    def source(st):                         # the node whose frames the state buffers
        if st.role == "sync":
            return nodes[st.name.split(f"_{st.owner}_sync_", 1)[1]]
        return next(a for a in nodes[st.owner].all_input_nodes if infos[a.name].S is not None)

    by_name_f = {s.name: s for s in flt.state_specs}
    frame_states = [s for s in res.state_specs if s.role in ("fifo", "sync", "hold") and infos[s.owner].spec.kind.value != "convt"]
    n_int = 0
    for s in frame_states:
        from_dq = "dequantize" in str(source(s).target)
        assert (s.dtype == torch.int8) == from_dq, (s.name, s.dtype, source(s).target)
        if from_dq:
            n_int += 1
            assert s.bytes_max * 4 == by_name_f[s.name].bytes_max
    assert n_int >= 2
    # every conv / pool that buffers integer frames reads straight from a dequantize
    fwd = res.forward_gm
    int_owners = {s.owner for s in frame_states if s.dtype == torch.int8 and s.role == "fifo"}
    temporal = [n for n in fwd.graph.nodes if n.meta.get("orig") in int_owners and
                ((n.op == "call_function" and "conv" in str(n.target)) or
                 (n.op == "call_module" and type(fwd.get_submodule(n.target)).__name__ == "StreamPool"))]
    assert temporal and all("dequantize" in str(n.all_input_nodes[0].target) for n in temporal)
    assert not any("dequantize" in str(n.target) and not n.users for n in res.forward_gm.graph.nodes)


def test_convert_pt2e_graph_holds_quantize_ops():
    """Guard the test above against quantizing nothing."""
    p, x = _prepared(by_name("residual_causal_and_noncausal"))
    p(x)
    q = convert_pt2e(p)
    targets = {str(n.target) for n in q.graph.nodes}
    assert "quantized_decomposed.quantize_per_tensor.default" in targets
    assert "quantized_decomposed.dequantize_per_channel.default" in targets


# --------------------------------------------------------------------------------------
# the prepared graph: calibrating on a stream
# --------------------------------------------------------------------------------------


def _observer_stats(p):
    return {name: (m.min_val.clone(), m.max_val.clone()) for name, m in p.named_modules() if hasattr(m, "min_val")}


@pytest.mark.parametrize("name", ["residual_causal_and_noncausal", "crnn", "unet_skip_1d"])
def test_streaming_calibration_matches_offline(name):
    """A min/max observer is chunk-invariant, so calibrating chunk by chunk gives the offline qparams."""
    entry = by_name(name)
    p_off, x = _prepared(entry, batch=2)
    p_str, _ = _prepared(entry, batch=2)
    data = _calibration(x)
    for xi in data:
        p_off(xi)

    res = streamize(p_str, x, entry.time_dim, batch_dim=entry.batch_dim)
    untouched = _observer_stats(p_str)
    assert all(torch.isinf(lo).all() or lo.numel() == 0 for lo, _ in untouched.values()), \
        "streamize's shape probes must not calibrate the observers"
    for xi in data:
        run = res.runner(batch_size=2)
        for chunk in torch.split(xi, 3, dim=entry.time_dim):
            run.feed(chunk)
        run.flush()

    # min/max themselves are exact; the values they see may not be -- a conv over a chunk
    # and over the whole sequence can round differently in the last bit
    off, stream = _observer_stats(p_off), _observer_stats(p_str)
    assert off.keys() == stream.keys() and off
    for k in off:
        for a, b in zip(off[k], stream[k]):
            assert torch.allclose(a, b, rtol=1e-6, atol=0), k
    assert torch.allclose(convert_pt2e(p_off)(x), convert_pt2e(p_str)(x), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("observer", [MovingAverageMinMaxObserver, HistogramObserver], ids=lambda o: o.__name__)
def test_chunk_dependent_observers_are_rejected(observer):
    entry = by_name("conv_causal_tcn")
    p, x = _prepared(entry, StaticInt8Quantizer(observer))
    with pytest.raises(UnsupportedOpError, match="depends on the chunking"):
        streamize(p, x, entry.time_dim, batch_dim=entry.batch_dim)


def test_per_channel_observer_along_time_is_rejected():
    class TimeChannel(StaticInt8Quantizer):
        """Observe the conv input per channel along the time axis (dim 2)."""
        def annotate(self, model):
            from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, QuantizationSpec
            spec = QuantizationSpec(dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_channel_affine,
                                    ch_axis=2, observer_or_fake_quant_ctr=PerChannelMinMaxObserver)
            for n in model.graph.nodes:
                if n.target == torch.ops.aten.conv1d.default:
                    n.meta["quantization_annotation"] = QuantizationAnnotation(input_qspec_map={n.args[0]: spec},
                                                                               _annotated=True)
            return model

    entry = by_name("conv_causal_tcn")
    p, x = _prepared(entry, TimeChannel())
    # the observer's per-channel buffers are sized by the example length, so the second
    # shape probe already fails inside the observer -- before the handler could say why
    with pytest.raises(StreamizationError):
        streamize(p, x, entry.time_dim, batch_dim=entry.batch_dim)


def test_fake_quantize_streams_once_its_observer_is_disabled():
    """QAT-style FakeQuantize: while observing it quantizes each chunk with the scale seen so far."""
    from torchao.quantization.pt2e import FakeQuantize, MinMaxObserver, disable_observer

    entry = by_name("residual_causal_and_noncausal")
    p, x = _prepared(entry, StaticInt8Quantizer(FakeQuantize.with_args(observer=MinMaxObserver)))
    for xi in _calibration(x):
        p(xi)
    with pytest.raises(UnsupportedOpError, match="observer enabled"):
        streamize(p, x, entry.time_dim, batch_dim=entry.batch_dim)
    p.apply(disable_observer)
    _, err = assert_streams_equal(p, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, gm=p, dtype=None)
    assert err < 1e-5


class _ConvBnNet(torch.nn.Module):
    """conv-bn-relu with a residual and a strided conv: prepare_qat_pt2e's conv-bn pattern."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.c1, self.b1 = nn.Conv1d(4, 8, 3, padding=1), nn.BatchNorm1d(8)
        self.c2, self.b2 = nn.Conv1d(8, 8, 5, padding=2), nn.BatchNorm1d(8)
        self.c3 = nn.Conv1d(8, 6, 3, stride=2, padding=1)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = torch.relu(self.b2(self.c2(y))) + y
        return self.c3(y)


@pytest.mark.slow   # ~15 s of QAT training
def test_qat_graph_streams_after_training():
    """QAT: fake-quant graph (observers frozen), its convert_pt2e graph, and the reference representation."""
    import copy
    from torchao.quantization.pt2e import disable_observer, move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import prepare_qat_pt2e

    torch.manual_seed(0)
    x = torch.randn(4, 4, 64)
    p = prepare_qat_pt2e(export_for_streaming(_ConvBnNet().train(), x), StaticInt8Quantizer(qat=True))
    opt = torch.optim.SGD(p.parameters(), lr=1e-2)
    for _ in range(10):
        loss = p(torch.randn_like(x)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    move_exported_model_to_eval(p)

    with pytest.raises(UnsupportedOpError, match="observer enabled"):
        streamize(p, x)
    p.apply(disable_observer)
    # exported in train mode, so the graph keeps BatchNorm's num_batches_tracked.add_(1)
    assert any(str(n.target) == "aten.add_.Tensor" for n in p.graph.nodes)
    for gm in (p, convert_pt2e(copy.deepcopy(p)), convert_pt2e(copy.deepcopy(p), use_reference_representation=True)):
        res, err = assert_streams_equal(gm, x, gm=gm, dtype=None, n_random=1)
        assert err < 1e-5, err
        if any("dequantize_per_tensor" in str(n.target) for n in gm.graph.nodes):   # the convert_pt2e graph
            assert any(s.dtype == torch.int8 for s in res.state_specs)


# --------------------------------------------------------------------------------------
# transposed convs, rewritten to sub-pixel form before quantization
# --------------------------------------------------------------------------------------

_CONVT_ENTRIES = [e for e in _ENTRIES if "convt" in e.tags]


@pytest.mark.parametrize("entry", _CONVT_ENTRIES, ids=lambda e: e.name)
def test_subpixel_quantized_convt_model_is_fully_fusable(entry):
    """After the rewrite a quantized encoder-decoder has no transposed conv and no float overlap-add
    left: it streams exactly, and in its steady graph every conv is a fusable dq -> conv -> q."""
    from test_steady import quantized_conv_patterns

    m = entry.build()
    x = entry.example_input()
    if entry.batch_dim is not None:
        x = torch.cat([x, x], dim=entry.batch_dim)           # keep the batch axis dynamic in export
    gm = export_for_streaming(m, x, entry.time_dim, entry.batch_dim, subpixel_convtranspose=True)
    p = prepare_pt2e(gm, StaticInt8Quantizer(backend_like=True))
    for xi in _calibration(x):
        p(xi)
    q = convert_pt2e(p)
    res, err = assert_streams_equal(q, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                    length_step=entry.length_step, n_random=1, gm=q, dtype=None)
    assert err < 1e-5, err
    assert not any(s.role == "tail" for s in res.state_specs)
    steady = res.export_steady(res.min_hop * max(1, 4 // res.min_hop)).export().module()
    convs = [n for n in steady.graph.nodes if n.op == "call_function" and "conv" in str(n.target)]
    assert convs and not any("transpose" in str(n.target) for n in convs)
    assert quantized_conv_patterns(steady) == len(convs)


# --------------------------------------------------------------------------------------
# the sub-pixel rewrite after convert_pt2e: the same integers, the same arithmetic
# --------------------------------------------------------------------------------------


def _act_scales(gm) -> list:
    return sorted(round(float(n.args[1]), 12) for n in gm.graph.nodes
                  if str(n.target) == "quantized_decomposed.quantize_per_tensor.default")


@pytest.mark.parametrize("per_channel", [False, True], ids=["per_tensor", "per_channel"])
@pytest.mark.parametrize("entry", _CONVT_ENTRIES, ids=lambda e: e.name)
def test_subpixel_after_convert_keeps_the_quantized_model(entry, per_channel):
    """Rewriting the converted graph keeps its int8 weights (rearranged) and every qparam: the reference
    is the model the user quantized, and the stream matches it."""
    from streamization.rewrite import subpixel_convtranspose
    from test_steady import quantized_conv_patterns

    x = entry.example_input()
    if entry.batch_dim is not None:
        x = torch.cat([x, x], dim=entry.batch_dim)
    gm = export_for_streaming(entry.build(), x, entry.time_dim, entry.batch_dim)
    p = prepare_pt2e(gm, StaticInt8Quantizer(backend_like=True, convt_per_channel=per_channel))
    for xi in _calibration(x):
        p(xi)
    q = convert_pt2e(p)
    q2 = subpixel_convtranspose(q)
    assert not any(n.op == "call_function" and "transpose" in str(n.target) for n in q2.graph.nodes)
    assert _act_scales(q2) == _act_scales(q)
    torch.testing.assert_close(q2(x), q(x), rtol=1e-5, atol=1e-6)
    res, err = assert_streams_equal(q2, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                    length_step=entry.length_step, n_random=1, gm=q2, dtype=None)
    assert verify_equivalence(q, res, x, hops=[res.min_hop]) < 1e-5          # against the ORIGINAL quantized model
    steady = res.export_steady(res.min_hop * max(1, 4 // res.min_hop)).export().module()
    convs = [n for n in steady.graph.nodes if n.op == "call_function" and "conv" in str(n.target)]
    assert quantized_conv_patterns(steady) == len(convs)


def test_subpixel_after_convert_rearranges_the_integers():
    """Per-channel: the sub-pixel weight holds the original int8 values, its scales are the original ones repeated
    per phase, and the unused taps hold the zero point -- nonzero here, so the fill matters."""
    import torch.ao.quantization.fx._decomposed  # noqa: F401
    from streamization.rewrite import subpixel_convtranspose, subpixel_weights

    qd, aten = torch.ops.quantized_decomposed, torch.ops.aten
    g = torch.Generator().manual_seed(0)
    root = torch.nn.Module()
    root.w = torch.randint(-128, 128, (4, 6, 3), generator=g, dtype=torch.int8)     # (Cin, Cout, k)
    root.s = torch.rand(6, generator=g) * 0.02 + 0.005
    root.z = torch.randint(-5, 6, (6,), generator=g, dtype=torch.int64)             # asymmetric
    root.b = torch.randn(6, generator=g)
    root.float_dec = torch.nn.ConvTranspose1d(6, 3, 4, stride=2, padding=1)        # an unquantized one next to it
    # the graph convert_pt2e leaves (built by hand: tracing would constant-fold a dequantize of constants)
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    dq = graph.call_function(qd.dequantize_per_channel.default,
                             (graph.get_attr("w"), graph.get_attr("s"), graph.get_attr("z"), 1, -128, 127, torch.int8))
    y = graph.call_function(aten.conv_transpose1d.default, (x, dq, graph.get_attr("b"), [2], [1]))
    y = graph.call_function(aten.relu.default, (y,))
    graph.output(graph.call_module("float_dec", (y,)))
    gm = torch.fx.GraphModule(root, graph)
    x = torch.randn(2, 4, 20)

    q2 = subpixel_convtranspose(gm)
    assert not any(n.op == "call_function" and "transpose" in str(n.target) for n in q2.graph.nodes)
    torch.testing.assert_close(q2(x), gm(x), rtol=1e-5, atol=1e-5)
    dqs = [n for n in q2.graph.nodes if str(n.target).startswith("quantized_decomposed.dequantize_per_channel")]
    assert len(dqs) == 1 and dqs[0].args[3] == 0
    ints, scales = getattr(q2, dqs[0].args[0].target), getattr(q2, dqs[0].args[1].target)
    want, _, _ = subpixel_weights(root.w, None, 2, 1, 1, fill=root.z)
    assert ints.dtype == torch.int8 and torch.equal(ints, want)
    assert torch.equal(scales, root.s.repeat(2))
    # k=3, s=2: phase 1 has one unused tap per channel, which must hold that channel's zero point
    assert torch.equal(ints[6:, :, 0], root.z.view(6, 1).expand(6, 4).to(torch.int8))
    assert_streams_equal(q2, x, gm=q2, dtype=None)


@pytest.mark.parametrize("per_channel", [False, True], ids=["per_tensor", "per_channel"])
def test_streamize_rewrites_quantized_transposed_convs_by_default(per_channel):
    """streamize(convert_pt2e graph) streams its quantized transposed convs in sub-pixel form by default;
    subpixel_convtranspose=False keeps the overlap-add. Both equal the quantized model."""
    entry = by_name("convt_basic")
    x = torch.cat([entry.example_input()] * 2)
    p = prepare_pt2e(export_for_streaming(entry.build(), x), StaticInt8Quantizer(backend_like=True,
                                                                                 convt_per_channel=per_channel))
    for xi in _calibration(x):
        p(xi)
    q = convert_pt2e(p)
    default, off = streamize(q, x), streamize(q, x, subpixel_convtranspose=False)
    assert not any(s.role == "tail" for s in default.state_specs)
    assert any(s.role == "tail" and s.dtype == torch.float32 for s in off.state_specs)
    for res in (default, off):
        assert verify_equivalence(q, res, x, hops=[1, res.min_hop, 3]) < 1e-5
