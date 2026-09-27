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
from streamization import StreamizationError, UnsupportedOpError, export_for_streaming, streamize  # noqa: E402
from test_export import _EXPORT_BAKES_LENGTH  # noqa: E402

_ENTRIES = [e for e in ZOO if e.expect_error is None and "pretrained" not in e.tags and e.name not in _EXPORT_BAKES_LENGTH]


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


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e.name)
def test_quantized_zoo_model_streams_exactly(entry):
    p, x = _prepared(entry)
    for xi in _calibration(x):
        p(xi)
    q = convert_pt2e(p)
    _, err = assert_streams_equal(q, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                  length_step=entry.length_step, n_random=1, gm=q, dtype=None)
    assert err < 1e-5, err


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
        _, err = assert_streams_equal(gm, x, gm=gm, dtype=None, n_random=1)
        assert err < 1e-5, err
