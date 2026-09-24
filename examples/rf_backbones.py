"""Validate streamization's receptive-field arithmetic against google-research/receptive_field.

That repository (the official implementation of Araujo et al., "Computing Receptive Fields of
Convolutional Neural Networks", Distill 2019; formerly `tf.contrib.receptive_field`) publishes a
table of receptive field / effective stride / effective padding for well-known TF-slim backbones.
`model_zoo/rf_backbones.py` ports those backbones to PyTorch; this script streamizes each one and
compares the three numbers, then prints the full per-node table for one of them.

    .venv/bin/python examples/rf_backbones.py

Writes output/rf_backbones/{report.txt,analysis.json}.
"""
import json
import os

import torch
import torch.fx as fx

from model_zoo import by_name
from model_zoo.rf_backbones import RF_REFERENCE, TIME_DIM
from streamization import streamize
from streamization.runner import verify_equivalence
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
DETAIL_MODEL = "resnet_v1_50"


def main():
    out_dir = model_output_dir(HERE, "rf_backbones")
    with tee_report(os.path.join(out_dir, "report.txt")):
        print(__doc__.strip().split("\n\n")[1])
        print()
        print("streamization analyses ONE axis; these backbones are symmetric in H and W, so the")
        print(f"H axis (time_dim={TIME_DIM} of an NCHW tensor) gives the published numbers.")
        print("  receptive field  = b - a + 1     effective stride = S     effective padding = -a")
        print()

        rows, results, worst_err = [], {}, 0.0
        header = f"{'model':<18}{'input':<18}{'ours (rf/stride/pad)':<24}{'reference':<24}{'stream err':<12}"
        print(header)
        print("-" * len(header))

        for name, expected in RF_REFERENCE.items():
            entry = by_name(name)
            torch.manual_seed(0)
            # float64, like the tests: 50-200 fp32 layers drift ~2e-6 from summation order alone,
            # which a fixed atol=1e-6 cannot tell from a bug
            model, x = entry.build().double(), entry.example_input().double()
            gm = fx.symbolic_trace(model)
            res = streamize(gm, x, time_dim=TIME_DIM)
            rep = res.analysis
            got = (int(rep.receptive_field), int(rep.effective_stride), int(rep.effective_padding))
            err = verify_equivalence(gm, res, x, hops=[res.min_hop, 2 * res.min_hop])
            worst_err = max(worst_err, err)
            ok = "OK" if got == expected else "MISMATCH"
            print(f"{name:<18}{str(tuple(x.shape)):<18}{'%d / %d / %d' % got:<24}"
                  f"{'%d / %d / %d' % expected:<24}{err:<12.2g}{ok}")
            rows.append({"model": name, "input_shape": list(x.shape), "ours": list(got),
                         "reference": list(expected), "match": got == expected,
                         "min_hop": res.min_hop, "lookahead": rep.lookahead,
                         "stream_max_abs_err": err})
            results[name] = res

        n_ok = sum(r["match"] for r in rows)
        print()
        print(f"{n_ok}/{len(rows)} models match the reference table; "
              f"worst streaming error vs the offline model: {worst_err:.2g}")

        print()
        print(f"=== per-node analysis of {DETAIL_MODEL} (columns a, b, rf are the reference "
              f"quantities per node) ===")
        print(results[DETAIL_MODEL].analysis)

        with open(os.path.join(out_dir, "analysis.json"), "w") as f:
            json.dump({"reference": "https://github.com/google-research/receptive_field",
                       "time_dim": TIME_DIM, "models": rows}, f, indent=2)
        print()
        print(f"wrote {os.path.join(out_dir, 'analysis.json')}")

    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
