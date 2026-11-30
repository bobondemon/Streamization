"""Compare streamize()'s streams with the authors' hand-written streaming versions of Demucs and GTCRN.

Both models ship an offline module and a streaming version written by hand: GTCRN's `StreamGTCRN` (explicit conv /
TRA / inter-RNN caches, weights converted from the offline module) and Demucs' `DemucsStreamer`. Here the stream
streamize() derives from the *offline* module and the authors' streamer are run side by side on every utterance of
the VoiceBank-DEMAND test set (824 noisy clips, batch 1), and both are compared with the official offline output:

    GTCRN            spectrum in, spectrum out, fed one STFT frame at a time
    Demucs, as is    the official streamer estimates the input's std on the fly; ours uses the whole-clip std,
                     which a real stream cannot know (it is glue left outside the core, see book section 5-1)
    Demucs, no norm  normalisation switched off on both sides, so they compute the same function

For each pair it prints how many utterances are bit-identical, the max |diff| relative to the reference's peak, and
the SNR of the difference. Two follow-up checks explain the numbers:
  * where in each 256-sample output block the official Demucs streamer's error falls (no-norm case);
  * the utterance where our no-norm Demucs stream is furthest from offline, rerun in float32 and float64 against
    the adapter's own offline output, to tell float32 rounding apart from a streaming error.

Data: the VoiceBank-DEMAND test split (132 MB, examples/data/vbdemand16k/), as in gtcrn_pt2e.py. Needs the audio
and gtcrn extras plus `denoiser` (see the README).

    .venv/bin/python examples/official_streamers.py              # all 824 utterances, about an hour
    .venv/bin/python examples/official_streamers.py --n 20       # a quicker look
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.fx as fx

from gtcrn_pt2e import load_split
from model_zoo.pretrained_demucs import DNS48_PERIOD, load_dns48, valid_length
from model_zoo.pretrained_gtcrn import import_upstream, load_gtcrn, load_state_dict, stft
from streamization import streamize
from _report_utils import model_output_dir, tee_report

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = model_output_dir(HERE, "official_streamers")
PAIRS = ("ours_vs_offline", "theirs_vs_offline", "ours_vs_theirs")
REL_TOL = (1e-6, 1e-5, 1e-4, 1e-3)


def compare(ref: torch.Tensor, x: torch.Tensor) -> dict:
    err = float(((ref.double() - x.double()) ** 2).sum())
    return {
        "exact": bool(torch.equal(ref, x)),
        "maxdiff": float((ref.double() - x.double()).abs().max()),
        "peak": float(ref.abs().max()),
        "snr": 10 * math.log10(float((ref.double() ** 2).sum()) / err) if err > 0 else float("inf"),
    }


def run_gtcrn(utts: list) -> list:
    up = import_upstream("gtcrn.py", "gtcrn_upstream")
    orig = up.GTCRN().eval()
    orig.load_state_dict(load_state_dict())
    st = import_upstream("stream/gtcrn_stream.py", "gtcrn_stream_upstream")
    cv = import_upstream("stream/modules/convert.py", "gtcrn_convert_upstream")
    theirs = st.StreamGTCRN().eval()
    cv.convert_to_stream(theirs, orig)
    res = streamize(fx.symbolic_trace(load_gtcrn()), stft(torch.from_numpy(utts[0][1])[None]), time_dim=2)

    rows = []
    for uid, noisy, _ in utts:
        x = stft(torch.from_numpy(noisy)[None])
        T = x.shape[2]
        y_off = orig(x)
        runner = res.runner()
        y_ours = torch.cat([runner.feed(x[:, :, i:i + 1]) for i in range(T)] + [runner.flush()], 2)
        # the cache shapes StreamGTCRN's own demo uses, batch 1
        conv, tra, inter = torch.zeros(2, 1, 16, 16, 33), torch.zeros(2, 3, 1, 1, 16), torch.zeros(2, 1, 33, 16)
        frames = []
        for i in range(T):
            y, conv, tra, inter = theirs(x[:, :, i:i + 1], conv, tra, inter)
            frames.append(y)
        y_theirs = torch.cat(frames, 2)
        rows.append({"id": uid, "ours_vs_offline": compare(y_off, y_ours),
                     "theirs_vs_offline": compare(y_off, y_theirs), "ours_vs_theirs": compare(y_theirs, y_ours)})
    return rows


def run_demucs(utts: list, normalize: bool, block_err: np.ndarray = None) -> list:
    from denoiser import pretrained
    from denoiser.demucs import DemucsStreamer
    orig = pretrained.dns48().eval()
    orig.normalize = normalize
    model = load_dns48()
    n0 = len(utts[0][1])
    x0 = torch.from_numpy(np.pad(utts[0][1], (0, valid_length(n0) - n0))).view(1, 1, -1)
    res = streamize(fx.symbolic_trace(model), model.normalise(x0)[0], time_dim=-1, length_step=DNS48_PERIOD)
    hop = res.min_hop

    rows = []
    for uid, noisy, _ in utts:
        n = len(noisy)
        L = valid_length(n)
        x = torch.from_numpy(np.pad(noisy, (0, L - n))).view(1, 1, -1)
        y_off = orig(x)[..., :n]
        # The whole-clip std is glue: computed outside the core, from the whole clip.
        xn, std = model.normalise(x) if normalize else (x, 1.0)
        runner = res.runner()
        y_ours = (std * torch.cat([runner.feed(xn[..., i:i + hop]) for i in range(0, L, hop)] + [runner.flush()], -1))[..., :n]
        streamer = DemucsStreamer(orig, dry=0, num_frames=1)
        raw, fl = x[0, :, :n], streamer.frame_length
        y_theirs = torch.cat([streamer.feed(raw[:, i:i + fl]) for i in range(0, n, fl)] + [streamer.flush()], -1)[None, :, :n]
        rows.append({"id": uid, "ours_vs_offline": compare(y_off, y_ours),
                     "theirs_vs_offline": compare(y_off, y_theirs), "ours_vs_theirs": compare(y_theirs, y_ours)})
        if block_err is not None:
            e = ((y_off - y_theirs).double()[0, 0] ** 2).numpy()
            m = n // streamer.stride * streamer.stride
            block_err += e[:m].reshape(-1, streamer.stride).sum(0)
    return rows


def summarise(name: str, rows: list):
    print(f"\n== {name}: {len(rows)} utterances")
    for pair in PAIRS:
        s = [r[pair] for r in rows]
        rel = np.array([v["maxdiff"] / v["peak"] for v in s])
        snr = np.array([v["snr"] for v in s])
        within = ", ".join(f"<= {t:.0e}: {int((rel <= t).sum())}" for t in REL_TOL)
        print(f"  {pair:18s} bit-identical {sum(v['exact'] for v in s):3d} | max|diff|/peak median {np.median(rel):.1e}, "
              f"worst {rel.max():.1e} | SNR worst {snr.min():.1f} dB, median {np.median(snr):.1f} dB")
        print(f"  {'':18s} max|diff|/peak {within}")


def float64_check(utts: list, uid: str):
    """Stream the no-norm Demucs core on one utterance in float32 and float64, against its own offline output."""
    noisy = next(u[1] for u in utts if u[0] == uid)
    n = len(noisy)
    L = valid_length(n)
    print(f"\nno-norm Demucs, worst utterance {uid}: our stream vs the adapter's own offline output")
    for dtype in (torch.float32, torch.float64):
        model = load_dns48().to(dtype)
        x = torch.from_numpy(np.pad(noisy, (0, L - n))).view(1, 1, -1).to(dtype)
        res = streamize(fx.symbolic_trace(model), x, time_dim=-1, length_step=DNS48_PERIOD)
        runner, hop = res.runner(), res.min_hop
        y = torch.cat([runner.feed(x[..., i:i + hop]) for i in range(0, L, hop)] + [runner.flush()], -1)[..., :n]
        c = compare(model(x)[..., :n], y)
        print(f"  {str(dtype):14s} max|diff| {c['maxdiff']:.1e}, SNR {c['snr']:.1f} dB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="a fixed random subset of the test set (default: all 824)")
    args = ap.parse_args()
    utts = load_split("test", n=args.n)
    print(f"VoiceBank-DEMAND test: {len(utts)} utterances, {sum(len(u[1]) for u in utts) / 16000:.0f} s of audio")

    results, t0 = {}, time.time()
    results["GTCRN"] = run_gtcrn(utts)
    results["Demucs, as is"] = run_demucs(utts, normalize=True)
    block_err = np.zeros(256)
    results["Demucs, no norm"] = run_demucs(utts, normalize=False, block_err=block_err)
    print(f"ran in {time.time() - t0:.0f} s")

    for name, rows in results.items():
        summarise(name, rows)

    share = block_err / block_err.sum()
    print("\nofficial Demucs streamer, no norm: share of its squared error by position in each 256-sample output block")
    print("  " + "  ".join(f"{32 * i:3d}-{32 * i + 31:3d}: {v:.0%}" for i, v in enumerate(share.reshape(8, 32).sum(1))))

    worst = min(results["Demucs, no norm"], key=lambda r: r["ours_vs_offline"]["snr"])["id"]
    float64_check(utts, worst)

    with open(os.path.join(OUT, "per_utterance.json"), "w") as f:
        json.dump(results, f)
    print(f"\nwrote {OUT}/report.txt and per_utterance.json")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
