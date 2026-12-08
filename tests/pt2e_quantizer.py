"""A minimal PT2E static quantizer for the tests.

torchao's own reference quantizer lives under `torchao.testing` (private) and its GRU
annotator assumes an explicit h0, so the tests carry their own: int8 activations around
every conv / linear / transposed conv, int8 weights (per output channel for conv and
linear), float bias, and int8 on the output of add / mul / cat. That covers every q/dq
pattern `convert_pt2e` produces for the model zoo.

`observer` picks the activation observer, so the same quantizer builds prepared graphs
whose observers are chunk-invariant (MinMax) or not (moving average, histogram).
`backend_like=True` also quantizes the output of relu and pooling, as a backend quantizer
does -- then every buffered input is a dequantize, which is what integer state needs.
`convt_per_channel=True` quantizes transposed-conv weights per output channel (axis 1).
"""
from __future__ import annotations

import torch
from torchao.quantization.pt2e.observer import MinMaxObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, QuantizationSpec, Quantizer

aten = torch.ops.aten

_WEIGHTED = {aten.conv1d.default: 0, aten.conv2d.default: 0, aten.conv1d.padding: 0, aten.conv2d.padding: 0,
             aten.linear.default: 0, aten.conv_transpose1d.default: None, aten.conv_transpose2d.input: None}
_OUTPUT_ONLY = {aten.add.Tensor, aten.mul.Tensor, aten.cat.default}
# what a backend quantizer (XNNPACK) also gives an int8 output: then every conv / pool input is a dequantize
_BACKEND_OUTPUTS = {aten.relu.default, aten.max_pool1d.default, aten.max_pool2d.default, aten.avg_pool1d.default,
                    aten.avg_pool2d.default}


def _is_float(n: torch.fx.Node) -> bool:
    """A backend quantizer observes only float tensors. A bool `mul` (a mask built as `(d >= 0) * (d < W)`, as
    oSpatialNet does) given an int8 output spec converts into a quantize of a bool, which fails at run time."""
    v = n.meta.get("val")
    return not isinstance(v, torch.Tensor) or v.dtype.is_floating_point


def act_spec(observer=MinMaxObserver) -> QuantizationSpec:
    return QuantizationSpec(dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_tensor_affine,
                            observer_or_fake_quant_ctr=observer)


def weight_spec(ch_axis, convt_per_channel: bool = False) -> QuantizationSpec:
    if ch_axis is None:                     # transposed conv: output channels are dim 1
        if convt_per_channel:
            return QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_channel_symmetric,
                                    ch_axis=1, observer_or_fake_quant_ctr=PerChannelMinMaxObserver)
        return QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_tensor_symmetric,
                                observer_or_fake_quant_ctr=MinMaxObserver)
    return QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_channel_symmetric,
                            ch_axis=ch_axis, observer_or_fake_quant_ctr=PerChannelMinMaxObserver)


def qat_specs():
    """Fake-quant versions of act_spec / weight_spec, as prepare_qat_pt2e wants them."""
    from torchao.quantization.pt2e import FusedMovingAvgObsFakeQuantize
    from torchao.quantization.pt2e.observer import MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver
    act = act_spec(FusedMovingAvgObsFakeQuantize.with_args(observer=MovingAverageMinMaxObserver))
    w = QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_channel_symmetric, ch_axis=0,
                         observer_or_fake_quant_ctr=FusedMovingAvgObsFakeQuantize.with_args(
                             observer=MovingAveragePerChannelMinMaxObserver))
    return act, w


class StaticInt8Quantizer(Quantizer):
    """`qat=True` annotates with FakeQuantize (per-channel weights) for prepare_qat_pt2e."""

    def __init__(self, observer=MinMaxObserver, qat: bool = False, backend_like: bool = False,
                 convt_per_channel: bool = False):
        super().__init__()
        self.observer = observer
        self.qat = qat
        self.convt_per_channel = convt_per_channel
        self.output_only = _OUTPUT_ONLY | (_BACKEND_OUTPUTS if backend_like else set())

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        act = act_spec(self.observer)
        if self.qat:
            act, qat_w = qat_specs()
        for n in model.graph.nodes:
            if n.op != "call_function":
                continue
            if n.target in _WEIGHTED:
                x, w = n.args[0], n.args[1]
                wspec = qat_w if self.qat and _WEIGHTED[n.target] == 0 else \
                    weight_spec(_WEIGHTED[n.target], self.convt_per_channel)
                n.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={x: act, w: wspec}, output_qspec=act, _annotated=True)
            elif n.target in self.output_only and all(isinstance(a, torch.fx.Node) for a in n.args[:1]) \
                    and _is_float(n):
                n.meta["quantization_annotation"] = QuantizationAnnotation(output_qspec=act, _annotated=True)
        return model

    def validate(self, model: torch.fx.GraphModule) -> None:
        pass
