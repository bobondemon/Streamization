"""Stream an int8 model on XNNPACK: PT2E quantize -> streamize -> export_steady -> ExecuTorch lowering.

Two models: a causal TCN, and an encoder-decoder whose transposed convs are rewritten to
sub-pixel form (`export_for_streaming(..., subpixel_convtranspose=True)`) so that they fuse.

    export_for_streaming -> prepare_pt2e -> calibrate -> convert_pt2e
      -> streamize                  (q/dq reference graph, integer FIFOs)
      -> export_steady(hop)         (fixed shapes, lengths folded, no-op narrow / pad removed)
      -> .export()                  (static ExportedProgram)
      -> to_edge_transform_and_lower(XnnpackPartitioner)  -> ExecuTorch program
      -> SteadyRunner(program=...)  (warm-up and flush in eager, steady calls on XNNPACK)

Needs the pt2e and executorch extras:
    uv pip install --python .venv/bin/python -e ".[pt2e,executorch]"
"""
import collections
import os
import warnings

import torch
import torch.nn as nn
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

from streamization import export_for_streaming, streamize
from streamization.runner import SteadyRunner
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "pt2e_xnnpack")
warnings.filterwarnings("ignore")


class TCN(nn.Module):
    """A causal residual TCN keyword-spotting front end: 40 mel bins in, 12 classes per frame out."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Conv1d(40, 64, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(64, 64, 3, dilation=d) for d in (1, 2, 4, 8))
        self.pads = [2 * d for d in (1, 2, 4, 8)]
        self.out = nn.Conv1d(64, 12, 1)

    def forward(self, x):                                    # (B, 40, T)
        y = torch.relu(self.inp(x))
        for conv, p in zip(self.blocks, self.pads):
            y = torch.relu(conv(nn.functional.pad(y, (p, 0)))) + y
        return self.out(y)                                   # (B, 12, T)


class EncDec(nn.Module):
    """A small enhancement-style encoder-decoder: two strided convs down, two transposed convs up."""

    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([nn.Conv1d(40, 64, 4, stride=2, padding=1), nn.Conv1d(64, 64, 4, stride=2, padding=1)])
        self.dec = nn.ModuleList([nn.ConvTranspose1d(64, 64, 4, stride=2, padding=1),
                                  nn.ConvTranspose1d(64, 40, 4, stride=2, padding=1)])

    def forward(self, x):                                    # (B, 40, T), T a multiple of 4
        for c in self.enc:
            x = torch.relu(c(x))
        x = torch.relu(self.dec[0](x))
        return self.dec[1](x)


def fusable(gm) -> tuple:
    """(convs a backend fuses as dq -> conv [-> relu] -> q, all convs)."""
    ok = total = 0
    for c in gm.graph.nodes:
        if c.op != "call_function" or "conv" not in str(c.target):
            continue
        total += 1
        out = c
        if len(out.users) == 1 and "relu" in str(next(iter(out.users)).target):
            out = next(iter(out.users))
        ok += "dequantize" in str(c.args[0].target) and bool(out.users) and \
            all("quantize_per_tensor" in str(u.target) for u in out.users)
    return ok, total


def encoder_decoder():
    """Transposed convs, three ways:
    as they are (float overlap-add, not fusable); rewritten to sub-pixel form before prepare_pt2e
    (the quantizer picks per-phase scales); rewritten after convert_pt2e -- what streamize does by
    default -- with the same int8 weights and scales, the original quantized model's arithmetic."""
    from streamization.rewrite import subpixel_convtranspose

    torch.manual_seed(0)
    model = EncDec().eval()
    x = torch.randn(2, 40, 64)
    calib = [torch.randn(2, 40, 64) for _ in range(8)]
    quantizer = lambda: XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))

    def quantize(gm):
        prepared = prepare_pt2e(gm, quantizer())
        for c in calib:
            prepared(c)
        return convert_pt2e(prepared)

    original = quantize(export_for_streaming(model, x))
    # (graph, streamize options): streamize rewrites the quantized transposed convs by default
    variants = {"as is": (original, {"subpixel_convtranspose": False}),
                "rewrite before prepare_pt2e": (quantize(export_for_streaming(model, x, subpixel_convtranspose=True)), {}),
                "after convert (the default)": (original, {})}

    def lowered(gm, xx):
        prog = Runtime.get().load_program(to_edge_transform_and_lower(
            torch.export.export(gm, (xx,)), partitioner=[XnnpackPartitioner()]).to_executorch().buffer)
        method = prog.load_method("forward")
        return prog, method

    xx = torch.randn(2, 40, 400)
    keep = [lowered(original, xx)]
    y_original = keep[0][1].execute([xx])[0]          # the original quantized model on XNNPACK, whole sequence
    print("\n== encoder-decoder with ConvTranspose1d (per-channel int8, XNNPACK)")
    for name, (q, options) in variants.items():
        result = streamize(q, x, **options)
        steady = result.export_steady(hop=4 * result.min_hop)
        ok, total = fusable(steady.export().module())
        roles = collections.Counter(f"{st.role}:{str(st.dtype).split('.')[-1]}" for st in result.state_specs)
        line = f"{name:28s}: {ok}/{total} convs fusable; states {dict(roles)}"
        if name != "as is":
            if q is original:                         # what streamize streamed: the rewritten graph
                q = subpixel_convtranspose(original, only_quantized=True)
            keep.append(lowered(q, xx))
            offline_same = torch.equal(keep[-1][1].execute([xx])[0], y_original)
            prog = Runtime.get().load_program(to_edge_transform_and_lower(
                steady.export(), partitioner=[XnnpackPartitioner()]).to_executorch().buffer)
            method = prog.load_method("forward")
            keep.append((prog, method))
            run = SteadyRunner(result, steady, program=lambda *a, m=method: tuple(m.execute([t.contiguous() for t in a])))
            outs = [run.feed(c) for c in torch.split(xx, steady.hop, dim=-1)]
            first = sum(o.shape[-1] for o in outs[:steady.warmup_calls]) + int(result.analysis.analysis.output_infos[0].rf)
            y = torch.cat(outs, dim=-1)
            n = y.shape[-1] - first
            stream_same = torch.equal(y.narrow(-1, first, n), y_original.narrow(-1, first, n))
            line += (f"\n{'':30s}on XNNPACK == the ORIGINAL quantized model on XNNPACK: offline {offline_same}, "
                     f"streamed (frames {first}..) {stream_same}")
        print(line)


def main():
    torch.manual_seed(0)
    model = TCN().eval()
    x = torch.randn(2, 40, 64)

    # 1. PT2E static int8, calibrated offline
    gm = export_for_streaming(model, x)
    prepared = prepare_pt2e(gm, XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True)))
    for _ in range(8):
        prepared(torch.randn(2, 40, 64))
    quantized = convert_pt2e(prepared)

    # 2. streamize, then specialise to steady state at 4 frames per call
    result = streamize(quantized, x)
    steady = result.export_steady(hop=4)
    print(f"min hop {result.min_hop}, steady hop {steady.hop}, warm-up calls {steady.warmup_calls}, "
          f"lookahead {result.analysis.analysis.output_infos[0].lookahead:.0f} frames")
    print(f"forward graph {len(result.forward_gm.graph.nodes)} nodes -> steady graph {len(steady.gm.graph.nodes)} nodes; "
          f"states {len(steady.state_names)} of {len(result.state_specs)} "
          f"({sum(s.bytes_steady for s in result.state_specs)} bytes, dtypes "
          f"{dict(collections.Counter(str(s.dtype) for s in result.state_specs))})")

    # 3. lower the steady graph to XNNPACK
    lowered = to_edge_transform_and_lower(steady.export(), partitioner=[XnnpackPartitioner()])
    ops = collections.Counter(str(n.target).split("::")[-1].split("(")[0].split(".")[0]
                              for n in lowered.exported_program().graph_module.graph.nodes if n.op == "call_function")
    print("lowered graph:", dict(ops))
    program = Runtime.get().load_program(lowered.to_executorch().buffer)
    method = program.load_method("forward")

    def on_xnnpack(*args):
        return tuple(method.execute(list(args)))

    # 4. stream 2 s of features (200 frames at 10 ms) through XNNPACK
    xx = torch.randn(2, 40, 200)
    run = SteadyRunner(result, steady, program=on_xnnpack)
    outs = [run.feed(c) for c in torch.split(xx, steady.hop, dim=-1)]
    tail = run.flush()
    y_xnn = torch.cat(outs + [tail], dim=-1)
    y_ref = SteadyRunner(result, steady).run(xx)                        # the same stream on the q/dq graph, eager

    off_program = Runtime.get().load_program(   # the offline model, lowered, on the whole sequence
        to_edge_transform_and_lower(torch.export.export(quantized, (xx,)), partitioner=[XnnpackPartitioner()]).to_executorch().buffer)
    y_off = off_program.load_method("forward").execute([xx])[0]

    # The warm-up calls run eagerly on the q/dq graph, whose rounding can differ from XNNPACK's by a step,
    # and the FIFOs carry those frames forward for one receptive field. After that, every frame is
    # computed by XNNPACK from XNNPACK frames -- the same integer arithmetic as the offline model.
    warm = sum(o.shape[-1] for o in outs[:steady.warmup_calls])
    rf = int(result.analysis.analysis.output_infos[0].rf)
    first = warm + rf
    n_steady = sum(o.shape[-1] for o in outs) - first
    same = torch.equal(y_xnn.narrow(-1, first, n_steady), y_off.narrow(-1, first, n_steady))
    step = next(n for n in reversed(list(quantized.graph.nodes))
                if str(n.target) == "quantized_decomposed.quantize_per_tensor.default").args[1]
    d_ref = (y_xnn - y_ref).abs()
    print(f"frames {first}..{first + n_steady - 1} (one receptive field after warm-up) on XNNPACK "
          f"== the offline model on XNNPACK: {same}")
    print(f"stream on XNNPACK vs the q/dq graph: max |diff| {d_ref.max():.2e} = {d_ref.max() / step:.1f} output steps, "
          f"{(d_ref > 0).float().mean():.1%} of values -- the backend's integer rounding, not streaming")


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
        encoder_decoder()
