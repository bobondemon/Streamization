"""End-to-end example: trace a conv-pool-GRU-linear model, print the analysis report, stream it chunk by chunk."""
import json
import os

import torch
import torch.fx as fx
import torch.nn as nn

from streamization import streamize
from streamization.runner import verify_equivalence
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "crnn")


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 8, 5, stride=2, padding=2)
        self.c2 = nn.Conv1d(8, 8, 3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.gru = nn.GRU(8, 16, batch_first=True)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):                     # (B, 1, T)
        y = torch.relu(self.c1(x))
        y = torch.relu(self.c2(y)) + y        # residual: the skip branch needs a 1-frame delay line
        y = self.pool(y)                      # (B, 8, T/4)
        y, _ = self.gru(y.transpose(1, 2))    # (B, T/4, 16)
        return self.fc(y)                     # (B, T/4, 4)


def main():
    torch.manual_seed(0)
    model = CRNN().eval()
    x = torch.randn(1, 1, 256)

    gm = fx.symbolic_trace(model)
    result = streamize(gm, x, time_dim=-1)

    print(result.analysis)                    # per-node receptive field / stride / padding / buffers
    print()
    print("state tensors:")
    for s in result.state_specs:
        print(f"  {s.name:24s} role={s.role:5s} shape={s.shape} init={s.init_frames} steady={s.steady_frames} max={s.max_frames}")
    print()
    print("streaming forward graph:")
    print(result.forward_gm.code)

    # drive it chunk by chunk
    runner = result.runner()
    hop = result.hop
    outs = []
    for i in range(0, x.shape[-1], hop):
        outs.append(runner.feed(x[..., i:i + hop]))
    outs.append(runner.flush())
    y_stream = torch.cat(outs, dim=1)
    y_offline = model(x)
    print(f"hop = {hop} frames; per-call output frames: {[o.shape[1] for o in outs[:8]]} ... ; "
          f"max |stream - offline| = {(y_stream - y_offline).abs().max():.2e}")
    print("max err over several hops:", verify_equivalence(gm, result, x, hops=(1, hop, 3 * hop, 64)))

    with open(os.path.join(OUT, "analysis.json"), "w") as f:
        json.dump(result.analysis.to_dict(), f, indent=2)


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
