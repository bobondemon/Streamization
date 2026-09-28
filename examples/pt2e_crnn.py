"""PT2E end to end: export the CRNN of crnn.py, calibrate it *on a stream*, quantize it, stream the int8 model.

    export_for_streaming -> prepare_pt2e -> streamize(prepared) + feed chunks (calibration)
                         -> convert_pt2e -> streamize(quantized) -> feed chunks

Needs torchao: `uv pip install --python .venv/bin/python -e ".[pt2e]"`.
"""
import os
import warnings

import torch
from torchao.quantization.pt2e.observer import MinMaxObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, QuantizationSpec, Quantizer

from crnn import CRNN
from streamization import export_for_streaming, streamize
from streamization.runner import SteadyRunner, verify_equivalence
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "pt2e_crnn")
aten = torch.ops.aten
# torch.export notes that nn.GRU re-assigns its flat weight list while tracing; harmless here
warnings.filterwarnings("ignore", message="The tensor attributes self.gru")


class ConvLinearInt8(Quantizer):
    """int8 activations around every conv / linear, int8 per-channel weights, float bias; the GRU stays float.

    A real deployment would use its backend's quantizer (e.g. XNNPACKQuantizer); this one
    is small enough to read and uses min/max observers, which a stream calibrates exactly.
    """
    act = QuantizationSpec(dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_tensor_affine,
                           observer_or_fake_quant_ctr=MinMaxObserver)
    weight = QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_channel_symmetric,
                              ch_axis=0, observer_or_fake_quant_ctr=PerChannelMinMaxObserver)

    def annotate(self, model):
        for n in model.graph.nodes:
            if n.target in (aten.conv1d.default, aten.linear.default):
                n.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={n.args[0]: self.act, n.args[1]: self.weight}, output_qspec=self.act, _annotated=True)
        return model

    def validate(self, model):
        pass


def stream(result, x, hop, batch):
    runner = result.runner(batch_size=batch)
    outs = [runner.feed(x[..., i:i + hop]) for i in range(0, x.shape[-1], hop)]
    outs.append(runner.flush())
    return outs


def main():
    torch.manual_seed(0)
    model = CRNN().eval()
    x = torch.randn(2, 1, 256)                 # batch 2: torch.export would specialise a batch of 1

    # 1. export with a dynamic time axis, then insert observers
    gm = export_for_streaming(model, x, time_dim=-1)
    prepared = prepare_pt2e(gm, ConvLinearInt8())

    # 2. calibrate on a stream: min/max over chunks is min/max over the sequence
    calib = [torch.randn(2, 1, 256) for _ in range(4)]
    cal_stream = streamize(prepared, x)
    for utt in calib:
        stream(cal_stream, utt, cal_stream.hop, 2)
    obs = [m for m in prepared.modules() if isinstance(m, MinMaxObserver)]
    print(f"calibrated {len(obs)} activation observers chunk by chunk, "
          f"e.g. input range [{obs[0].min_val:.3f}, {obs[0].max_val:.3f}]")

    # 3. quantize and streamize the int8 graph
    quantized = convert_pt2e(prepared)
    n_qdq = sum("quantize_per" in str(n.target) for n in quantized.graph.nodes)
    result = streamize(quantized, x)
    print(f"convert_pt2e graph: {n_qdq} quantize/dequantize nodes")
    print()
    print(result.analysis)
    print()
    # a state whose input is a dequantize holds the integer frames (int_state=True, the default)
    print("state tensors:")
    for st in result.state_specs:
        print(f"  {st.name:44s} {st.role:5s} {str(st.dtype):14s} steady {st.bytes_steady:4d} B  init={st.init_value}")
    print()

    # 4. stream it and compare with the quantized offline model (the reference) and the float one
    hop = result.hop
    y_stream = torch.cat(stream(result, x, hop, 2), dim=1)
    y_q, y_f = quantized(x), model(x)
    print(f"hop = {hop} frames; max |stream - quantized offline| = {(y_stream - y_q).abs().max():.2e}; "
          f"max |quantized - float| = {(y_q - y_f).abs().max():.2e} (quantization error)")
    print("max err over several hops:", verify_equivalence(quantized, result, x, hops=(1, hop, 3 * hop, 64)))

    # 5. the steady-state graph: fixed shapes, ready for torch.export / a backend (see examples/pt2e_xnnpack.py)
    steady = result.export_steady(hop)
    y_steady = SteadyRunner(result, steady).run(x)
    print(f"steady graph: {len(result.forward_gm.graph.nodes)} -> {len(steady.gm.graph.nodes)} nodes, "
          f"{steady.warmup_calls} warm-up call(s), states {steady.state_names}; "
          f"same stream: {torch.equal(y_steady, y_stream)}; exports: {type(steady.export()).__name__}")


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
