"""Validate streamization on a real, pre-trained, low-latency speech-enhancement model (Demucs dns48) with real audio.

Steps
  1. download a noisy 16 kHz speech clip (VOiCES, babble noise; torchaudio tutorial asset, 160 KB)
  2. offline reference  = original `denoiser` Demucs.forward (utterance-level normalisation included)
  3. adapter            = model_zoo.pretrained_demucs.DemucsStreamable (== original on valid lengths)
  4. streamize the adapter, print the analysis report, stream the clip in 16 ms chunks and flush
  5. compare stream vs offline, write the wavs, cross-check latency against the official DemucsStreamer

Demucs architecture (dns48 defaults: chin=chout=1, hidden=48, depth=5, kernel_size=8, stride=4,
resample=4, causal=True, growth=2, glu=True; see denoiser.demucs.Demucs):

    wav (B,1,L)
      -> normalize            divide by the utterance std (done outside the graph here, see .normalise())
      -> pad to valid_length  so every conv below consumes its input exactly, no leftover samples
      -> resample x4          upsample2 x2, a symmetric windowed-sinc FIR (the *only* non-causal op:
                               interpolating one sample needs ~56 taps of future input either side)
      -> encoder x5           Conv1d(k=8,s=4) -> ReLU -> Conv1d(.,.,1) -> GLU, channels 1->48->96->192->384->768,
                               time axis /4 each layer; every layer's output is stashed for a decoder skip
      -> LSTM bottleneck      BLSTM(chin=768, bi=not causal): causal=True picks a *unidirectional* LSTM here
                               and only here does the `causal` flag change the graph
      -> decoder x5           skip-add (U-Net) -> Conv1d(.,.,1) -> GLU -> ConvTranspose1d(k=8,s=4), time axis x4
      -> resample /4          downsample2 x2, symmetric sinc FIR again (mirrors the upsample's lookahead)
      -> trim to L, x std     undo the padding and the normalization

Where causal lives: the encoder/decoder convs have no padding, so each already only reads a bounded,
fixed window of input (no unbounded future) regardless of `causal` -- they're streamed by carrying the
few boundary samples across chunks (state), not by anything the `causal` flag changes. `causal` only
switches the LSTM between unidirectional (bounded lookahead, unbounded receptive field into the past)
and bidirectional (needs the whole future sequence). The one place true lookahead comes from is the
sinc resampling FIR (symmetric kernel), which is why this model is "low-latency" rather than 0-latency.
`model_zoo.pretrained_demucs.DemucsStreamable` requires `causal=True` and swaps that resampling FIR for
an equivalent ConvTranspose1d/Conv1d so `streamization.streamize()` (see the analysis it prints below)
can derive the exact lookahead/receptive-field/state-buffer sizes from the graph instead of them being
hand-derived, as they are in the original package's `denoiser.demucs.DemucsStreamer`.
"""
import json
import math
import os
import time
import urllib.request

import numpy as np
import soundfile as sf
import torch
import torch.fx as fx

from model_zoo.pretrained_demucs import DNS48_PERIOD, load_dns48, valid_length
from streamization import streamize
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = model_output_dir(HERE, "demucs_dns48")
NOISY_URL = "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-rm1-babb-mc01-stu-clo.wav"
SR = 16_000


def snr_db(ref, x):
    return 10 * math.log10(float((ref ** 2).sum()) / max(float(((ref - x) ** 2).sum()), 1e-20))


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    noisy_path = os.path.join(DATA, os.path.basename(NOISY_URL))
    if not os.path.exists(noisy_path):
        print(f"downloading {NOISY_URL} -> {noisy_path}")
        urllib.request.urlretrieve(NOISY_URL, noisy_path)
    audio, sr = sf.read(noisy_path, dtype="float32")
    assert sr == SR, sr
    if audio.ndim > 1:
        audio = audio.mean(1)
    L = valid_length(len(audio))
    x = torch.from_numpy(np.pad(audio, (0, L - len(audio)))).view(1, 1, -1)
    print(f"noisy clip: {len(audio)} samples ({len(audio) / SR:.2f} s), padded to valid length {L}")

    # ---- offline reference with the untouched pre-trained model -------------------------------
    from denoiser import pretrained
    orig = pretrained.dns48().eval()
    with torch.no_grad():
        t0 = time.time()
        y_ref = orig(x)
        t_off = time.time() - t0

    # ---- adapter + streamization ---------------------------------------------------------------
    model = load_dns48()
    xn, std = model.normalise(x)
    gm = fx.symbolic_trace(model)
    t0 = time.time()
    res = streamize(gm, xn, time_dim=-1, length_step=DNS48_PERIOD)
    print(f"streamize() took {time.time() - t0:.1f} s")
    rep = res.analysis
    an = rep.analysis
    print()
    print(rep.to_table())
    print()
    look = an.lookahead
    print(f"min hop            = {res.min_hop} samples = {1000 * res.min_hop / SR:.1f} ms")
    print(f"lookahead          = {look:.0f} samples = {1000 * look / SR:.2f} ms  (algorithmic latency = lookahead + hop = "
          f"{1000 * (look + res.min_hop) / SR:.1f} ms at the minimal hop)")
    print(f"receptive field    = {an.receptive_field} (LSTM: unbounded past)")
    print(f"keeping buffer     = {rep.keeping_bytes / 1024:.1f} KiB steady, {rep.keeping_bytes_max / 1024:.1f} KiB max ({len(res.state_specs)} state tensors)")
    print(f"working buffer     = {rep.working_bytes / 1024:.1f} KiB (peak at '{rep.working_peak_node}')")

    # ---- stream in 16 ms chunks ----------------------------------------------------------------
    hop = res.min_hop
    runner = res.runner()
    outs, first = [], None
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, L, hop):
            y = runner.feed(xn[..., i:i + hop])
            outs.append(y)
            if first is None and y.shape[-1] > 0:
                first = (i + hop, y.shape[-1])
        outs.append(runner.flush())
    t_stream = time.time() - t0
    y_stream = std * torch.cat(outs, -1)
    print()
    print(f"first output after {first[0]} input samples ({1000 * first[0] / SR:.1f} ms), {first[1]} frames; "
          f"then {outs[3].shape[-1]} frames per {hop}-sample chunk")
    print(f"offline {t_off:.2f} s, streaming {t_stream:.2f} s for {L / SR:.2f} s of audio (RTF {t_stream / (L / SR):.2f}, "
          f"{1000 * t_stream / (L / hop):.1f} ms per chunk)")
    err = (y_stream - y_ref).abs().max().item()
    print(f"stream vs offline: max |diff| = {err:.2e}, SNR = {snr_db(y_ref, y_stream):.1f} dB, lengths {y_stream.shape[-1]} / {y_ref.shape[-1]}")
    print(f"enhanced vs noisy: {snr_db(y_ref, x):.1f} dB 'SNR' (how much the model changed the signal)")

    sf.write(os.path.join(OUT, "noisy.wav"), audio, SR)
    sf.write(os.path.join(OUT, "enhanced_offline.wav"), y_ref[0, 0, :len(audio)].numpy(), SR)
    sf.write(os.path.join(OUT, "enhanced_stream.wav"), y_stream[0, 0, :len(audio)].numpy(), SR)
    print(f"wrote {OUT}/noisy.wav, enhanced_offline.wav, enhanced_stream.wav")

    with open(os.path.join(OUT, "analysis.json"), "w") as f:
        json.dump(rep.to_dict(), f, indent=2)

    # ---- cross-check with the authors' hand-written streamer ----------------------------------
    try:
        from denoiser.demucs import DemucsStreamer
        streamer = DemucsStreamer(orig, dry=0, num_frames=1)
        print()
        print(f"official DemucsStreamer: frame_length={streamer.frame_length} samples ({1000 * streamer.frame_length / SR:.1f} ms), "
              f"total_length={streamer.total_length} ({1000 * streamer.total_length / SR:.1f} ms incl. resample lookahead "
              f"{streamer.resample_lookahead})")
        with torch.no_grad():
            pieces = []
            for i in range(0, L, streamer.frame_length):
                pieces.append(streamer.feed(x[0, :, i:i + streamer.frame_length]))
            pieces.append(streamer.flush())
        y_official = torch.cat(pieces, -1)[None]
        n = min(y_official.shape[-1], y_ref.shape[-1])
        print(f"official streamer vs offline: SNR = {snr_db(y_ref[..., :n], y_official[..., :n]):.1f} dB "
              f"(it uses a running normalisation, so it is only an approximation of the offline model); "
              f"ours vs offline: {snr_db(y_ref, y_stream):.1f} dB")
    except Exception as e:  # pragma: no cover
        print("official streamer cross-check skipped:", type(e).__name__, e)


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
