"""Why a quantized stream is not always bit-identical to its offline model, checked node by node.

A convert_pt2e graph computes in float between its quantize / dequantize pairs. A chunk gives an op a different
input length than the whole sequence, so the float result can differ in its last bits, and a value that sits
right on a rounding tie (x.5 steps) can round to the neighbouring step. This script shows that this -- and nothing
else -- is where the stream and the offline model part:

  1. one Conv1d(64, 64, k=5) between int8 activations, 2 x 8000 frames streamed one frame at a time: the float
     conv outputs differ in the last bits, a handful of the int8 outputs differ, each by exactly one step;
  2. the PTQ int8 GTCRN of gtcrn_pt2e.py (same checkpoint, quantizer and 200 calibration utterances) on the
     VoiceBank-DEMAND test set, one utterance at a time. Every activation quantize node's input -- the float value
     right before rounding -- becomes an extra graph output, so the stream and offline both report it. A node is a
     *source* of difference when its int8 output differs while every quantize node upstream of it is identical:
     whatever changed it happened in float since the last rounding. For each source the script prints how far its
     differing values sat from a tie.

The int8 values are recomputed with the quantize op itself: it rounds x * (1 / scale), which can land on the
other side of a tie than x / scale.

Data and extras as gtcrn_pt2e.py (pt2e, executorch, gtcrn, audio; 547 MB into examples/data/vbdemand16k/).

    .venv/bin/python examples/gtcrn_pt2e_rounding.py              # all 824 test utterances, about 40 minutes
    .venv/bin/python examples/gtcrn_pt2e_rounding.py --n 20       # a quicker look
"""
import argparse
import copy
import json
import os
import random
import time
import warnings

import torch
from torch.utils._pytree import tree_flatten

from gtcrn_pt2e import example_input, load_split, ptq
from model_zoo.pretrained_gtcrn import fold_batchnorms, load_gtcrn, stft
from streamization import export_for_streaming, streamize
from _report_utils import model_output_dir, tee_report

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "gtcrn_pt2e_rounding")
QT = "quantized_decomposed.quantize_per_tensor.default"


def quantize(x: torch.Tensor, qp: tuple) -> torch.Tensor:
    scale, zp, lo, hi = qp
    return torch.ops.quantized_decomposed.quantize_per_tensor(x, scale, zp, lo, hi, torch.int8).to(torch.int32)


def qparams(n) -> tuple:
    return float(n.args[1]), int(n.args[2]), int(n.args[3]), int(n.args[4])


def stream_calls(result, x: torch.Tensor, time_dim: int, batch: int) -> list:
    """Every call's output, one frame at a time, then the flush."""
    run = result.runner(batch_size=batch)
    return [run.feed(x.narrow(time_dim, i, 1)) for i in range(x.shape[time_dim])] + [run.flush()]


def concat_calls(calls: list, offline: list) -> list:
    """Per output leaf, concatenate the calls along the dim where they add up to the offline size."""
    out = []
    for k, ref in enumerate(offline):
        pieces = [tree_flatten(c)[0][k] for c in calls]
        dims = [d for d in range(ref.dim()) if any(p.shape[d] != ref.shape[d] for p in pieces)]
        out.append(torch.cat(pieces, dims[0] if dims else 0))
    return out


# --------------------------------------------------------------------------------------
# 1. one conv
# --------------------------------------------------------------------------------------


def one_conv():
    from torchao.quantization.pt2e.observer import MinMaxObserver, PerChannelMinMaxObserver
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, QuantizationSpec, Quantizer

    act = QuantizationSpec(dtype=torch.int8, quant_min=-128, quant_max=127, qscheme=torch.per_tensor_affine,
                           observer_or_fake_quant_ctr=MinMaxObserver)
    weight = QuantizationSpec(dtype=torch.int8, quant_min=-127, quant_max=127, qscheme=torch.per_channel_symmetric,
                              ch_axis=0, observer_or_fake_quant_ctr=PerChannelMinMaxObserver)

    class ConvInt8(Quantizer):
        def __init__(self, output: bool):
            super().__init__()
            self.output = output

        def annotate(self, gm):
            for n in gm.graph.nodes:
                if n.target == torch.ops.aten.conv1d.default:
                    n.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={n.args[0]: act, n.args[1]: weight},
                        output_qspec=act if self.output else None, _annotated=True)
            return gm

        def validate(self, gm):
            pass

    torch.manual_seed(0)
    conv = torch.nn.Conv1d(64, 64, 5, padding=2).eval()
    x = torch.randn(2, 64, 8000)
    calib = [torch.randn(2, 64, 8000) for _ in range(4)]
    graphs = {}
    for output in (False, True):          # without / with the output quantized: the float value, then its int8
        p = prepare_pt2e(export_for_streaming(conv, x, time_dim=-1), ConvInt8(output))
        for c in calib:
            p(c)
        graphs[output] = convert_pt2e(p)
    qp = qparams([n for n in graphs[True].graph.nodes if str(n.target) == QT][-1])
    f_off = graphs[False](x)
    f_st = torch.cat(stream_calls(streamize(graphs[False], x), x, -1, 2), -1)
    q_off = graphs[True](x)
    q_st = torch.cat(stream_calls(streamize(graphs[True], x), x, -1, 2), -1)
    diff = q_off != q_st
    print("1. Conv1d(64, 64, k=5), int8 activations, 2 x 8000 frames fed one frame at a time")
    print(f"   float output: bit-identical {torch.equal(f_off, f_st)}, max |diff| {(f_off - f_st).abs().max():.1e}")
    print(f"   int8 output:  {int(diff.sum())} of {diff.numel()} values differ, "
          f"by {sorted({round(float(v) / qp[0]) for v in (q_off - q_st).abs()[diff]})} step(s)")
    inv = 1.0 / qp[0]
    for idx in diff.nonzero()[:3].tolist():
        a, b = float(f_off[tuple(idx)] * inv), float(f_st[tuple(idx)] * inv)
        print(f"   at {idx}: x / scale offline {a:.7f}, stream {b:.7f}")


# --------------------------------------------------------------------------------------
# 2. GTCRN
# --------------------------------------------------------------------------------------


def instrumented(q, folded: set):
    """A copy of q that also returns every activation quantize node's input (unfolded to (B, T, ...))."""
    gm = copy.deepcopy(q)
    out = next(n for n in gm.graph.nodes if n.op == "output")
    x = next(n for n in gm.graph.nodes if n.op == "placeholder")
    extra = []
    for n in [n for n in gm.graph.nodes if str(n.target) == QT]:
        a = n.args[0]
        if n.name in folded:              # (B*T, ...) batch-major: a graph output must keep (B, T, ...)
            with gm.graph.inserting_before(out):
                b = gm.graph.call_function(torch.ops.aten.sym_size.int, (x, 0))
                a = gm.graph.call_function(torch.ops.aten.reshape.default,
                                           (a, [b, -1] + [int(s) for s in a.meta["val"].shape[1:]]))
        extra.append(a)
    first = out.args[0][0] if isinstance(out.args[0], (tuple, list)) else out.args[0]
    out.args = ((first, *extra),)
    info = gm.graph._codegen.pytree_info
    gm.graph._codegen.pytree_info = info._replace(out_spec=tree_flatten(tuple(range(1 + len(extra))))[1])
    gm.recompile()
    return gm


def gtcrn(n_test):
    train = load_split("train")
    calib = random.Random(1).sample(train, 200)               # as gtcrn_pt2e.py
    del train
    t0 = time.time()
    q = ptq(fold_batchnorms(load_gtcrn("vctk")), calib)
    plain = streamize(q, example_input(), time_dim=2)
    infos = plain.analysis.analysis.infos
    qnodes = [n for n in q.graph.nodes if str(n.target) == QT]
    folded = {n.name for n in qnodes if infos.get(n.args[0].name) is not None
              and infos[n.args[0].name].spec.extra.get("folded")}
    ancestors = {}                       # quantize nodes upstream of each node
    for n in q.graph.nodes:
        ancestors[n.name] = set().union(*[ancestors[a.name] | ({a.name} if str(a.target) == QT else set())
                                          for a in n.all_input_nodes])
    gm = instrumented(q, folded)
    res = streamize(gm, example_input(), time_dim=2)
    qps = [qparams(n) for n in qnodes]
    print(f"\n2. PTQ int8 GTCRN: {len(qnodes)} activation quantize nodes ({len(folded)} with time folded into the "
          f"batch dim), built in {time.time() - t0:.0f} s")

    test = load_split("test", n_test)
    rows, identical = [], 0
    for uid, noisy, _ in test:
        x = stft(torch.from_numpy(noisy)[None])
        off = list(gm(x))
        st = concat_calls(stream_calls(res, x, 2, 1), off)
        # the extra outputs must not change what the stream computes
        assert torch.equal(torch.cat(stream_calls(plain, x, 2, 1), 2), st[0]), uid
        if torch.equal(off[0], st[0]):
            identical += 1
            continue
        i_off = {n.name: quantize(off[i + 1], qps[i]) for i, n in enumerate(qnodes)}
        i_st = {n.name: quantize(st[i + 1], qps[i]) for i, n in enumerate(qnodes)}
        differs = {k for k in i_off if not torch.equal(i_off[k], i_st[k])}
        for i, n in enumerate(qnodes):
            if n.name not in differs or ancestors[n.name] & differs:
                continue
            inv = 1.0 / qps[i][0]
            a, b = off[i + 1] * inv, st[i + 1] * inv
            mask = i_off[n.name] != i_st[n.name]
            tie = torch.maximum((a[mask] - a[mask].floor() - 0.5).abs(), (b[mask] - b[mask].floor() - 0.5).abs())
            rows.append({"utt": uid, "node": n.name, "values": int(mask.sum()),
                         "steps": int((i_off[n.name] - i_st[n.name]).abs()[mask].max()),
                         "tie_distance": float(tie.max()), "example": [float(a[mask][0]), float(b[mask][0])]})

    n_diff = len(test) - identical
    per_utt = {}
    for r in rows:
        per_utt[r["utt"]] = per_utt.get(r["utt"], 0) + 1
    print(f"   {len(test)} utterances, one at a time: {identical} bit-identical, {n_diff} differ")
    if rows:
        print(f"   sources of difference: {len(rows)} in {len(per_utt)} utterances "
              f"({min(per_utt.values())} to {max(per_utt.values())} per utterance), {sum(r['values'] for r in rows)} "
              f"values rounded to another step")
        print(f"   those values: by {sorted({r['steps'] for r in rows})} step(s); farthest from a tie "
              f"{max(r['tie_distance'] for r in rows):.5f} steps")
        for r in rows[:3]:
            print(f"   e.g. {r['utt']} {r['node']}: x / scale offline {r['example'][0]:.7f}, stream {r['example'][1]:.7f}")
    with open(os.path.join(OUT, "sources.json"), "w") as f:
        json.dump({"utterances": len(test), "identical": identical, "sources": rows}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="a fixed random subset of the test set (default: all 824)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()
    one_conv()
    gtcrn(args.n)
    print(f"\nran in {time.time() - t0:.0f} s; wrote {OUT}/report.txt and sources.json")


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
