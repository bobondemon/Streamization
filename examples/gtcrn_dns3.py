"""Validate streamization on a second real, pre-trained speech-enhancement model (GTCRN, ICASSP 2024) with real audio.

Steps
  1. the same noisy 16 kHz clip as examples/demucs_dns48.py (VOiCES, babble noise; torchaudio tutorial asset)
  2. STFT (n_fft 512, hop 256, sqrt-Hann) -- outside the graph, as in the official infer.py
  3. offline reference  = the official `gtcrn.py` GTCRN with the DNS3 checkpoint (pinned commit, see model_zoo)
  4. adapter            = model_zoo.pretrained_gtcrn.GTCRNStreamable (== the official model, bit for bit)
  5. streamize the adapter, print the analysis report, stream the spectrum one frame (16 ms) at a time
  6. compare stream vs offline and against the authors' hand-written streaming model (stream/gtcrn_stream.py)

GTCRN architecture ((B, 257, T, 2) complex spectrum -> complex ratio mask; 48 k parameters, 33 MMAC/s):

    spec (B,257,T,2)
      -> (|X|, Re, Im)             3 channels, (B,3,T,257)
      -> ERB band merge            Linear over frequency: 257 -> 129 bins
      -> SFE                       nn.Unfold (1,3) over frequency (rewritten as a one-hot depthwise conv)
      -> encoder                   2x Conv2d (1,5) stride 2 over frequency; 3x GTConvBlock: causal F.pad on time +
                                   depthwise Conv2d (3,3) dilated 1/2/5 on time, channel split/shuffle, and
                                   TRA = mean over frequency -> GRU over time -> sigmoid gate
      -> 2x DPGRNN                 intra: bidirectional GRU over *frequency*, every frame on its own -- time is
                                   folded into the batch dim, (B,T,F,C) -> (B*T,F,C); inter: GRU over time with
                                   frequency merged into the batch, (B*F,T,C); LayerNorm over (F,C)
      -> decoder                   the mirror image with ConvTranspose2d, U-Net skips
      -> ERB band split, mask      complex multiplication with the input spectrum

Everything along time is causal (left padding, unidirectional GRUs), so the streamed model has zero lookahead in
STFT frames: frame t of the enhanced spectrum is final as soon as frame t of the input arrives. The algorithmic
latency of the whole system is the STFT's: one 512-sample window (32 ms). The authors wrote a streaming version
by hand, with explicit caches for the dilated convs, the TRA GRUs and the inter-frame GRUs; streamize() derives
the same caches from the graph.
"""
import json
import math
import os
import time
import urllib.request

import soundfile as sf
import torch
import torch.fx as fx

from model_zoo.pretrained_gtcrn import HOP, import_upstream, istft, load_gtcrn, load_state_dict, stft
from streamization import streamize
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = model_output_dir(HERE, "gtcrn_dns3")
NOISY_URL = "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-rm1-babb-mc01-stu-clo.wav"
SR = 16_000


def snr_db(ref, x):
    return 10 * math.log10(float((ref ** 2).sum()) / max(float(((ref - x) ** 2).sum()), 1e-20))


def main():
    os.makedirs(DATA, exist_ok=True)
    noisy_path = os.path.join(DATA, os.path.basename(NOISY_URL))
    if not os.path.exists(noisy_path):
        print(f"downloading {NOISY_URL} -> {noisy_path}")
        urllib.request.urlretrieve(NOISY_URL, noisy_path)
    audio, sr = sf.read(noisy_path, dtype="float32")
    assert sr == SR, sr
    if audio.ndim > 1:
        audio = audio.mean(1)
    x = stft(torch.from_numpy(audio)[None])         # (1, 257, T, 2)
    T = x.shape[2]
    print(f"noisy clip: {len(audio)} samples ({len(audio) / SR:.2f} s) -> {T} STFT frames of {HOP} samples")

    # ---- offline reference with the untouched official model ------------------------------------
    up = import_upstream("gtcrn.py", "gtcrn_upstream")
    orig = up.GTCRN().eval()
    orig.load_state_dict(load_state_dict())
    with torch.no_grad():
        t0 = time.time()
        y_ref = orig(x)
        t_off = time.time() - t0

    # ---- adapter + streamization ---------------------------------------------------------------
    model = load_gtcrn()
    with torch.no_grad():
        print(f"adapter vs official model: max |diff| = {(model(x) - y_ref).abs().max().item():.1e}")
    t0 = time.time()
    res = streamize(fx.symbolic_trace(model), x, time_dim=2)
    print(f"streamize() took {time.time() - t0:.1f} s")
    rep = res.analysis
    an = rep.analysis
    print()
    print(rep.to_table())
    print()
    print(f"min hop            = {res.min_hop} STFT frame = {1000 * res.min_hop * HOP / SR:.0f} ms")
    print(f"lookahead          = {an.lookahead:.0f} frames (+ the STFT window: 32 ms algorithmic latency)")
    print(f"receptive field    = {an.receptive_field} (GRUs: unbounded past)")
    print(f"keeping buffer     = {rep.keeping_bytes / 1024:.1f} KiB steady, {rep.keeping_bytes_max / 1024:.1f} KiB max ({len(res.state_specs)} state tensors)")
    print(f"working buffer     = {rep.working_bytes / 1024:.1f} KiB (peak at '{rep.working_peak_node}')")

    # ---- stream one frame at a time ------------------------------------------------------------
    runner = res.runner()
    outs = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(T):
            outs.append(runner.feed(x[:, :, i:i + 1]))
        outs.append(runner.flush())
    t_stream = time.time() - t0
    y_stream = torch.cat(outs, dim=2)
    print()
    print(f"offline {t_off:.2f} s, streaming {t_stream:.2f} s for {len(audio) / SR:.2f} s of audio (RTF {t_stream / (len(audio) / SR):.2f}, "
          f"{1000 * t_stream / T:.1f} ms per frame)")
    err = (y_stream - y_ref).abs().max().item()
    w_ref, w_stream = istft(y_ref)[0], istft(y_stream)[0]
    print(f"stream vs offline: spectrum max |diff| = {err:.2e}; waveform SNR = {snr_db(w_ref, w_stream):.1f} dB")
    n = min(len(audio), len(w_ref))
    print(f"enhanced vs noisy: {snr_db(w_ref[:n], torch.from_numpy(audio[:n])):.1f} dB 'SNR' (how much the model changed the signal)")

    sf.write(os.path.join(OUT, "noisy.wav"), audio, SR)
    sf.write(os.path.join(OUT, "enhanced_offline.wav"), w_ref.numpy(), SR)
    sf.write(os.path.join(OUT, "enhanced_stream.wav"), w_stream.numpy(), SR)
    print(f"wrote {OUT}/noisy.wav, enhanced_offline.wav, enhanced_stream.wav")
    with open(os.path.join(OUT, "analysis.json"), "w") as f:
        json.dump(rep.to_dict(), f, indent=2)

    # ---- cross-check with the authors' hand-written streaming model -----------------------------
    st = import_upstream("stream/gtcrn_stream.py", "gtcrn_stream_upstream")
    cv = import_upstream("stream/modules/convert.py", "gtcrn_convert_upstream")
    ref = st.StreamGTCRN().eval()
    cv.convert_to_stream(ref, orig)
    with torch.no_grad():
        conv_cache, tra_cache, inter_cache = torch.zeros(2, 1, 16, 16, 33), torch.zeros(2, 3, 1, 1, 16), torch.zeros(2, 1, 33, 16)
        frames = []
        for i in range(T):
            y, conv_cache, tra_cache, inter_cache = ref(x[:, :, i:i + 1], conv_cache, tra_cache, inter_cache)
            frames.append(y)
    y_official = torch.cat(frames, dim=2)
    print()
    print("authors' StreamGTCRN caches: conv (2,1,16,16,33), TRA (2,3,1,1,16), inter-RNN (2,1,33,16) = "
          f"{4 * (2 * 16 * 16 * 33 + 2 * 3 * 16 + 2 * 33 * 16) / 1024:.1f} KiB")
    print(f"authors' stream vs offline: max |diff| = {(y_official - y_ref).abs().max().item():.2e}; "
          f"ours vs theirs: {(y_stream - y_official).abs().max().item():.2e}")


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
