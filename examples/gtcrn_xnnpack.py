"""GTCRN int8 on XNNPACK: is the stream bit-identical to the offline model on the same backend?

For the PTQ models of examples/gtcrn_pt2e.py (all-int8 and mixed precision):

    streamize -> export_steady(hop=1 frame, static_warmup=True) -> ExecuTorch + XNNPACK (steady + warm-up graphs)
    the offline graph, exported at T frames -> ExecuTorch + XNNPACK

and 20 VoiceBank-DEMAND test utterances (their first T = 32 frames) are run through both, the stream twice:

* eager warm-up   -- the first call runs `forward_gm` in PyTorch (the q/dq graph), the rest on XNNPACK;
* static warm-up  -- every call on XNNPACK.

The offline graph unrolls GTCRN's GRUs over all T frames, which makes its lowering slow (~20 min at T = 32);
the whole run takes about 55 minutes. Needs the pt2e, executorch and gtcrn extras.

    .venv/bin/python examples/gtcrn_xnnpack.py
"""
import copy
import json
import os
import random
import time
import warnings

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime

from gtcrn_pt2e import MIXED, example_input, load_split, ptq
from model_zoo.pretrained_gtcrn import fold_batchnorms, load_gtcrn, stft
from streamization import rnn_ops_to_aten, streamize
from streamization.runner import SteadyRunner
from _report_utils import model_output_dir, tee_report

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "gtcrn_pt2e")
T, N = 32, 20
_KEEP = []                              # a loaded Method must not outlive its Program


def lower(ep):
    """ExecuTorch + XNNPACK: (callable, delegates, convs left outside a delegate)."""
    lo = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    g = lo.exported_program().graph_module.graph
    delegates = sum("executorch_call_delegate" in str(n.target) for n in g.nodes)
    outside = sum(n.op == "call_function" and "conv" in str(n.target) for n in g.nodes)
    program = Runtime.get().load_program(lo.to_executorch().buffer)
    method = program.load_method("forward")
    _KEEP.append((program, method))
    return (lambda *a: tuple(method.execute([v.contiguous() for v in a]))), delegates, outside


def main():
    train, test = load_split("train"), load_split("test")
    utts = random.Random(0).sample([u for u in test if stft(torch.from_numpy(u[1])[None]).shape[2] >= T], N)
    calib = random.Random(1).sample(train, 200)
    fp = fold_batchnorms(load_gtcrn("vctk"))
    report = {}
    for tag, float_modules in (("int8", ()), ("mixed", MIXED)):
        t0 = time.time()
        q = ptq(copy.deepcopy(fp), calib, float_modules)
        res = streamize(q, example_input(), time_dim=2)
        st = res.export_steady(hop=1, batch_size=1, static_warmup=True)
        stream_prog, delegates, outside = lower(st.export())
        warm_progs = [lower(w.export())[0] for w in st.warmup]
        print(f"[{tag}] steady graph + {len(warm_progs)} warm-up graph(s) lowered in {time.time() - t0:.0f} s: "
              f"{delegates} delegates, {outside} convs outside one", flush=True)
        t0 = time.time()
        x0 = stft(torch.from_numpy(utts[0][1])[None])[:, :, :T].contiguous()   # contiguous: export records dim order
        offline, delegates, outside = lower(torch.export.export(rnn_ops_to_aten(copy.deepcopy(q)), (x0,)))
        print(f"[{tag}] offline graph (T={T}) lowered in {time.time() - t0:.0f} s: {delegates} delegates, "
              f"{outside} convs outside one", flush=True)

        rows = []
        for uid, noisy, _ in utts:
            x = stft(torch.from_numpy(noisy)[None])[:, :, :T].contiguous()
            y_off = offline(x)[0]
            with torch.no_grad():
                y_qdq = q(x)
            row = {"id": uid, "max_abs_xnnpack_vs_qdq": float((y_off - y_qdq).abs().max()),
                   "peak": float(y_off.abs().max())}
            for mode, warm in (("eager_warmup", None), ("static_warmup", warm_progs)):
                run = SteadyRunner(res, st, program=stream_prog, warmup_programs=warm)
                y = torch.cat([run.feed(x[:, :, i:i + 1]) for i in range(T)], dim=2)
                same = (y == y_off).all(dim=(0, 1, 3))
                row[mode] = {"frames_identical": int(same.sum()), "max_abs": float((y - y_off).abs().max()),
                             "first_diff_frame": int((~same).nonzero()[0]) if (~same).any() else None}
            rows.append(row)
        for mode in ("eager_warmup", "static_warmup"):
            exact = sum(r[mode]["frames_identical"] == T for r in rows)
            print(f"[{tag}] {mode:13s}: stream == offline on XNNPACK in all {T} frames of {exact}/{N} utterances; "
                  f"{sum(r[mode]['frames_identical'] for r in rows)}/{N * T} frames identical; "
                  f"max |stream - offline| {max(r[mode]['max_abs'] for r in rows):.3g}", flush=True)
        print(f"[{tag}] for scale: max |XNNPACK offline - q/dq offline| {max(r['max_abs_xnnpack_vs_qdq'] for r in rows):.3g} "
              f"(output peak {max(r['peak'] for r in rows):.3g})", flush=True)
        report[tag] = rows
    with open(os.path.join(OUT, "xnnpack_bitexact.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "xnnpack_report.txt")):
        main()
