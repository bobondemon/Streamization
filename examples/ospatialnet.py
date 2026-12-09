"""Is online SpatialNet really streamable? Four narrow-band variants of one multichannel speech model, random weights.

online SpatialNet (oSpatialNet) works on a multichannel STFT, (B, F, T, 2 * mics), and alternates two blocks:

  * cross-band: time folded into the batch, (B*T, H, F); convs along frequency and a linear across all frequencies,
    every frame on its own;
  * narrow-band: frequency folded into the batch, (B*F, T, H); a model over time, the same for every frequency.

Only the narrow-band block touches time, and it comes in variants. This script builds the model with each and asks
the tool whether it streams:

  msa       masked self-attention over the last W frames, then a causal T-ConvFFN  -> streams, window attention
  ret       retention (recurrent form), then the T-ConvFFN                         -> streams, one scan per head
  mamba     a Mamba in place of each of the two                                      -> streams, a selective scan
  causal    self-attention over all past frames (no window)                          -> refused: its state grows

For each one that streams it prints the report, checks the stream against offline for several hops, and times
one-frame calls. The sizes are scaled down and the weights random: the point is what streams and at what cost,
not the enhancement quality. No download needed.
"""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import Mamba, MultiScaleRetention, StreamizationError, streamize
from streamization.runner import verify_equivalence
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "ospatialnet")

MICS, FREQS, FRAMES = 6, 65, 200          # a 6-mic, 128-point STFT; 200 frames of example input
H, HEADS, LAYERS = 32, 4, 2               # hidden size, attention / retention heads, layers
W = 50                                    # msa: frame i attends to frames i-W+1 .. i
DECAYS = [1 - 2 ** -d for d in (4, 5, 6, 7)]   # ret: one decay per head, effective lengths 16 .. 128 frames


class CrossBand(nn.Module):
    """(B, F, T, H) -> same; every frame on its own: a grouped conv along frequency, then a linear across all
    frequencies per group (an einsum), each with a residual."""

    def __init__(self, groups: int = 4, squeeze: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(H)
        self.fconv = nn.Conv1d(H, H, 5, padding="same", groups=groups)
        self.squeeze = nn.Conv1d(H, squeeze, 1)
        self.full_w = nn.Parameter(torch.randn(squeeze, FREQS, FREQS) / FREQS ** 0.5)
        self.full_b = nn.Parameter(torch.zeros(squeeze, FREQS))
        self.unsqueeze = nn.Conv1d(squeeze, H, 1)

    def forward(self, x):
        B, Fq, T, _ = x.shape
        y = self.norm(x).permute(0, 2, 3, 1).reshape(B * T, H, Fq)           # time folded into the batch
        x = x + F.silu(self.fconv(y)).reshape(B, T, H, Fq).permute(0, 3, 1, 2)
        y = self.squeeze(x.permute(0, 2, 3, 1).reshape(B * T, H, Fq))
        y = self.unsqueeze(F.silu(torch.einsum("...gf,gkf->...gk", y, self.full_w) + self.full_b))
        return x + y.reshape(B, T, H, Fq).permute(0, 3, 1, 2)


class TConvFFN(nn.Module):
    """(B*F, T, H) -> same: pointwise in, a causal grouped conv over time, GroupNorm over (H, F) of each frame, out."""

    def __init__(self, k: int = 5):
        super().__init__()
        self.k = k
        self.ffn_in = nn.Conv1d(H, 2 * H, 1)
        self.tconv = nn.Conv1d(2 * H, 2 * H, k, groups=8)
        self.gn = nn.GroupNorm(8, 2 * H)
        self.ffn_out = nn.Conv1d(2 * H, H, 1)

    def forward(self, y, B: int):
        BF, T, _ = y.shape
        y = F.silu(self.ffn_in(y.transpose(1, 2)))                               # (B*F, 2H, T)
        y = F.silu(self.tconv(F.pad(y, (self.k - 1, 0))))                        # causal: pad the past only
        y = y.reshape(B, BF // B, -1, T).transpose(1, 3).reshape(B * T, -1, BF // B)   # (B*T, 2H, F)
        y = self.gn(y).reshape(B, T, -1, BF // B).transpose(1, 3).reshape(BF, -1, T)
        return self.ffn_out(F.silu(y)).transpose(1, 2)


class SelfAttention(nn.Module):
    """(B*F, T, H) -> same. With `window`, frame i attends to frames i-window+1 .. i (a band mask built from the
    length, as NBSS does); without it, to every past frame."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.in_proj = nn.Linear(H, 3 * H)
        self.out_proj = nn.Linear(H, H)

    def forward(self, y):
        BF, T, _ = y.shape
        q, k, v = self.in_proj(y).unflatten(-1, (3, HEADS, H // HEADS)).permute(2, 0, 3, 1, 4)
        i = torch.arange(T, device=y.device)
        rel = i[:, None] - i[None, :]
        keep = rel >= 0 if self.window is None else (rel >= 0) * (rel < self.window)
        mask = torch.where(keep, 0.0, float("-inf")).to(y.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(o.transpose(1, 2).reshape(BF, T, H))


class NarrowBand(nn.Module):
    """(B, F, T, H) -> same, frequency folded into the batch: a model over time, then a feed-forward, each after a
    LayerNorm and with a residual."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self.norm1, self.norm2 = nn.LayerNorm(H), nn.LayerNorm(H)
        if kind == "msa":
            self.time = SelfAttention(W)
        elif kind == "causal":
            self.time = SelfAttention(None)
        elif kind == "ret":
            self.time = MultiScaleRetention(H, HEADS, DECAYS)
        elif kind == "mamba":
            self.time = Mamba(H, d_state=16, d_conv=4)
        else:
            raise ValueError(kind)
        self.ffn = Mamba(H, d_state=16, d_conv=4) if kind == "mamba" else TConvFFN()

    def forward(self, x):
        B, Fq, T, _ = x.shape
        x = x + self.time(self.norm1(x).reshape(B * Fq, T, H)).reshape(B, Fq, T, H)
        y = self.norm2(x).reshape(B * Fq, T, H)
        y = self.ffn(y) if self.kind == "mamba" else self.ffn(y, B)
        return x + y.reshape(B, Fq, T, H)


class OnlineSpatialNet(nn.Module):
    """(B, F, T, 2 * mics) -> (B, F, T, 2): a causal conv encoder over time, LAYERS x (cross-band, narrow-band),
    a linear decoder to one complex spectrum."""

    def __init__(self, kind: str):
        super().__init__()
        self.enc = nn.Conv1d(2 * MICS, H, 3)
        self.blocks = nn.ModuleList([nn.ModuleList([CrossBand(), NarrowBand(kind)]) for _ in range(LAYERS)])
        self.dec = nn.Linear(H, 2)

    def forward(self, x):
        B, Fq, T, C = x.shape
        y = self.enc(F.pad(x.reshape(B * Fq, T, C).transpose(1, 2), (2, 0)))   # causal: pad the past only
        x = y.transpose(1, 2).reshape(B, Fq, T, H)
        for cross, narrow in self.blocks:
            x = narrow(cross(x))
        return self.dec(x)


def run(kind: str, x: torch.Tensor):
    print(f"==== narrow-band = {kind} " + "=" * 60)
    torch.manual_seed(0)
    model = OnlineSpatialNet(kind).eval()
    t0 = time.time()
    try:
        res = streamize(model, x, time_dim=2)
    except StreamizationError as e:
        print(f"refused after {time.time() - t0:.1f} s, {type(e).__name__}:")
        print(f"  {e}")
        print()
        return
    print(f"streamize() took {time.time() - t0:.1f} s")
    rep = res.analysis
    an = rep.analysis
    print(f"min hop          = {res.min_hop} frame")
    print(f"lookahead        = {an.lookahead:.0f} frames")
    print(f"receptive field  = {an.receptive_field:g} frames")
    print(f"keeping buffer   = {rep.keeping_bytes / 1024:.1f} KiB steady, {rep.keeping_bytes_max / 1024:.1f} KiB max "
          f"({len(res.state_specs)} state tensors)")
    print(f"working buffer   = {rep.working_bytes / 1024:.1f} KiB (peak at '{rep.working_peak_node}')")

    err = verify_equivalence(model, res, x, hops=(1, 3, 16, 64), atol=1e-4, rtol=1e-4)
    print(f"stream vs offline, hops 1 / 3 / 16 / 64: max |diff| = {err:.1e}")

    runner = res.runner()
    with torch.no_grad():
        t0 = time.time()
        for i in range(FRAMES):
            runner.feed(x[:, :, i:i + 1])
        t_stream = time.time() - t0
        runner.flush()
    print(f"one frame per call: {1000 * t_stream / FRAMES:.2f} ms per frame (PyTorch eager, CPU)")
    with open(os.path.join(OUT, f"report_{kind}.txt"), "w") as f:
        f.write(rep.to_table())
    print()


def main():
    torch.manual_seed(0)
    x = torch.randn(1, FREQS, FRAMES, 2 * MICS)
    print(f"input: {MICS} mics, {FREQS} frequencies, {FRAMES} frames; H = {H}, {LAYERS} layers")
    print()
    for kind in ("msa", "ret", "mamba", "causal"):
        run(kind, x)


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
