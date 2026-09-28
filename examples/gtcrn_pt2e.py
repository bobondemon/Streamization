"""GTCRN (ICASSP 2024) through PT2E: PTQ and QAT with the XNNPACK quantizer, then streamized, on VoiceBank-DEMAND.

    fold BatchNorm -> export_for_streaming -> prepare_pt2e / prepare_qat_pt2e (XNNPACKQuantizer, int8 -- all of it,
      or "mixed": the I/O stages and the first encoder layers left float)
      -> calibrate (PTQ) or fine-tune (QAT) on VoiceBank-DEMAND train utterances -> convert_pt2e
      -> streamize -> stream the test set one STFT frame (16 ms) at a time

Every model is scored on the VoiceBank-DEMAND test set (824 pairs; speakers and noises unseen in training)
with PESQ (wide band), STOI and SI-SNR, offline and streamed. The float model is the official checkpoint
trained on this dataset, so its row can be checked against the paper (SI-SNR 18.83, PESQ 2.87, STOI 0.940).

Data: the 16 kHz copy of VoiceBank-DEMAND on Hugging Face (JacobLinCool/VoiceBank-DEMAND-16k, CC BY 4.0):
the test split (132 MB) and one of the five train shards (415 MB, ~2300 pairs) are downloaded into
examples/data/vbdemand16k/. Needs the pt2e, executorch and gtcrn extras (`uv sync --all-extras`).

    .venv/bin/python examples/gtcrn_pt2e.py                     # everything (about an hour on a laptop CPU)
    .venv/bin/python examples/gtcrn_pt2e.py --n-test 100 --qat-steps 100      # a quicker look

Utterances are batched with zero frames after the shorter ones. GTCRN is causal (lookahead 0 frames), so the
padding cannot change an utterance's own output frames -- batched offline and streamed results are exact.
"""
import argparse
import copy
import io
import json
import math
import os
import random
import time
import urllib.request
import warnings

import numpy as np
import soundfile as sf
import torch

from model_zoo.pretrained_gtcrn import HOP, N_FFT, fold_batchnorms, istft, load_gtcrn, stft
from streamization import export_for_streaming, streamize
from _report_utils import model_output_dir, tee_report

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "vbdemand16k")
OUT = model_output_dir(HERE, "gtcrn_pt2e")
HF = "https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/resolve/main/data/"
SPLITS = {"test": "test-00000-of-00001.parquet", "train": "train-00004-of-00005.parquet"}
SR = 16_000


# --------------------------------------------------------------------------------------
# data and metrics
# --------------------------------------------------------------------------------------


def load_split(split: str, n=None, seed: int = 0) -> list:
    """[(id, noisy, clean)] float32 numpy arrays at 16 kHz; `n` picks a fixed random subset."""
    import pyarrow.parquet as pq
    path = os.path.join(DATA, SPLITS[split])
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        print(f"downloading {HF + SPLITS[split]} -> {path}")
        urllib.request.urlretrieve(HF + SPLITS[split], path)
    rows = pq.read_table(path).to_pylist()
    if n is not None and n < len(rows):
        rows = sorted(random.Random(seed).sample(rows, n), key=lambda r: r["id"])
    out = []
    for r in rows:
        noisy, sr1 = sf.read(io.BytesIO(r["noisy"]["bytes"]), dtype="float32")
        clean, sr2 = sf.read(io.BytesIO(r["clean"]["bytes"]), dtype="float32")
        assert sr1 == sr2 == SR
        out.append((r["id"], noisy, clean))
    return out


def si_snr(ref: np.ndarray, est: np.ndarray) -> float:
    ref, est = ref - ref.mean(), est - est.mean()
    target = (est @ ref) / (ref @ ref + 1e-12) * ref
    return 10 * math.log10((target @ target) / (((est - target) ** 2).sum() + 1e-12) + 1e-12)


def scores(pairs: list) -> dict:
    """Mean PESQ (wb), STOI and SI-SNR over [(clean, enhanced)]."""
    from pesq import pesq
    from pystoi import stoi
    p, s, q = [], [], []
    for clean, enh in pairs:
        n = min(len(clean), len(enh))
        clean, enh = clean[:n].astype(np.float64), enh[:n].astype(np.float64)
        p.append(pesq(SR, clean, enh, "wb"))
        s.append(stoi(clean, enh, SR, extended=False))
        q.append(si_snr(clean, enh))
    return {"PESQ": float(np.mean(p)), "STOI": float(np.mean(s)), "SI-SNR": float(np.mean(q))}


def batches(utts: list, size: int):
    """Utterances sorted by length, in batches (similar lengths waste less padding)."""
    order = sorted(range(len(utts)), key=lambda i: len(utts[i][1]))
    for k in range(0, len(order), size):
        yield [order[j] for j in range(k, min(k + size, len(order)))]


def padded_spec(waves: list) -> tuple:
    """Each utterance's own STFT, zero frames appended to the longest: (B, 257, T, 2), frame counts."""
    specs = [stft(torch.from_numpy(w)[None])[0] for w in waves]
    T = max(s.shape[1] for s in specs)
    x = torch.zeros(len(specs), specs[0].shape[0], T, 2)
    for i, s in enumerate(specs):
        x[i, :, :s.shape[1]] = s
    return x, [s.shape[1] for s in specs]


def to_waves(y: torch.Tensor, frames: list, lengths: list) -> list:
    return [istft(y[i:i + 1, :, :f])[0, :n].numpy() for i, (f, n) in enumerate(zip(frames, lengths))]


def enhance(fn, utts: list, batch: int = 16) -> list:
    """[enhanced waveform] with fn((B, 257, T, 2)) -> (B, 257, T, 2)."""
    out = [None] * len(utts)
    with torch.no_grad():
        for idx in batches(utts, batch):
            waves = [utts[i][1] for i in idx]
            x, frames = padded_spec(waves)
            for i, w in zip(idx, to_waves(fn(x), frames, [len(w) for w in waves])):
                out[i] = w
    return out


def stream_fn(result, hop: int = 1):
    """fn for `enhance`: feed the batch `hop` frames at a time through the streaming graph, then flush."""
    def fn(x):
        runner = result.runner(batch_size=x.shape[0])
        outs = [runner.feed(x[:, :, i:i + hop]) for i in range(0, x.shape[2], hop)]
        outs.append(runner.flush())
        return torch.cat(outs, dim=2)
    return fn


# --------------------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------------------


# GTCRN's input features are *linear* |X|, Re, Im, and its output multiplies the spectrum by a mask: one int8
# scale per tensor cannot hold a speech spectrum's dynamic range there. Mixed precision keeps the I/O stages
# and the first encoder layers (whose inputs still carry that range) in float; the rest is int8.
MIXED = ("feat", "erb.erb_fc", "erb.ierb_fc", "mask", "encoder.en_convs.0", "encoder.en_convs.1",
         "encoder.en_convs.2")


def quantizer(qat: bool, float_modules=()):
    """XNNPACK's int8 quantizer (per-channel weights), leaving the ops of `float_modules` unannotated (float).

    XNNPACKQuantizer.set_module_name(name, None) is not supported (it asserts), so the annotations of every
    node whose nn_module_stack passes through one of `float_modules` are removed after it has annotated."""
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (XNNPACKQuantizer,
                                                                         get_symmetric_quantization_config)
    from torchao.quantization.pt2e.quantizer import Quantizer

    inner = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True, is_qat=qat))

    class FloatModules(Quantizer):
        def annotate(self, gm):
            gm = inner.annotate(gm)
            for n in gm.graph.nodes:
                paths = [v[0] for v in n.meta.get("nn_module_stack", {}).values()]
                if any(p == k or p.startswith(k + ".") for p in paths for k in float_modules):
                    n.meta.pop("quantization_annotation", None)
            return gm

        def validate(self, gm):
            inner.validate(gm)
    return FloatModules()


def example_input() -> torch.Tensor:
    """Batch 2: torch.export specialises a size-1 axis."""
    return stft(0.1 * torch.randn(2, SR))


def ptq(model, calib: list, float_modules=(), batch: int = 16):
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    prepared = prepare_pt2e(export_for_streaming(model, example_input(), time_dim=2), quantizer(False, float_modules))
    enhance(prepared, calib, batch)                     # the observers (histogram for activations) record
    return convert_pt2e(prepared)


def hybrid_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """GTCRN's training loss (loss.py upstream): compressed complex + magnitude MSE, plus SI-SNR."""
    def parts(s):
        mag = torch.sqrt(s[..., 0] ** 2 + s[..., 1] ** 2 + 1e-12)
        return mag, s[..., 0] / mag ** 0.7, s[..., 1] / mag ** 0.7
    pm, pr, pi = parts(pred)
    tm, tr, ti = parts(true)
    mse = torch.nn.functional.mse_loss
    yp, yt = istft(pred), istft(true)
    yt = (yt * yp).sum(-1, keepdim=True) * yt / (yt.pow(2).sum(-1, keepdim=True) + 1e-8)
    sisnr = -torch.log10(yt.norm(dim=-1) ** 2 / ((yp - yt).norm(dim=-1) ** 2 + 1e-8) + 1e-8).mean()
    return 30 * (mse(pr, tr) + mse(pi, ti)) + 70 * mse(pm ** 0.3, tm ** 0.3) + sisnr


def qat(model, train: list, steps: int, float_modules=(), batch: int = 16, seconds: float = 2.0, lr: float = 1e-4,
        log=print):
    """prepare_qat_pt2e, fine-tune on random `seconds` crops with GTCRN's loss, convert."""
    from torchao.quantization.pt2e import move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
    prepared = prepare_qat_pt2e(export_for_streaming(model.train(), example_input(), time_dim=2),
                                quantizer(True, float_modules))
    opt = torch.optim.Adam(prepared.parameters(), lr=lr)
    rng = random.Random(0)
    n = int(seconds * SR)
    t0 = time.time()
    for step in range(1, steps + 1):
        noisy, clean = [], []
        for _, nw, cw in rng.sample(train, batch):
            if len(nw) < n:
                nw, cw = np.pad(nw, (0, n - len(nw))), np.pad(cw, (0, n - len(cw)))
            s = rng.randrange(len(nw) - n + 1)
            noisy.append(nw[s:s + n]), clean.append(cw[s:s + n])
        x = stft(torch.from_numpy(np.stack(noisy)))
        y = stft(torch.from_numpy(np.stack(clean)))
        loss = hybrid_loss(prepared(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 50 == 0:
            log(f"  QAT step {step:4d}/{steps}: loss {loss.item():.4f} ({time.time() - t0:.0f} s)")
    move_exported_model_to_eval(prepared)
    return convert_pt2e(prepared)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-test", type=int, default=None, help="test utterances (default: all 824)")
    ap.add_argument("--n-calib", type=int, default=200, help="train utterances for PTQ calibration")
    ap.add_argument("--qat-steps", type=int, default=600, help="QAT fine-tuning steps (0: skip QAT)")
    ap.add_argument("--hop", type=int, default=1, help="stream hop in STFT frames")
    args = ap.parse_args()
    torch.manual_seed(0)

    test = load_split("test", args.n_test)
    train = load_split("train")
    calib = random.Random(1).sample(train, args.n_calib)
    print(f"VoiceBank-DEMAND 16 kHz: {len(test)} test pairs, {len(train)} train pairs "
          f"({args.n_calib} for PTQ calibration, all for QAT)")

    rows, table = {}, []

    def score(name, enhanced, wall):
        m = scores([(c, e) for (_, _, c), e in zip(test, enhanced)])
        rows[name] = {**m, "seconds": wall}
        table.append(f"| {name:34s} | {m['PESQ']:.3f} | {m['STOI']:.4f} | {m['SI-SNR']:6.2f} |")
        print(f"{name:36s} PESQ {m['PESQ']:.3f}  STOI {m['STOI']:.4f}  SI-SNR {m['SI-SNR']:6.2f} dB  ({wall:.0f} s)")
        return enhanced

    def timed(fn):
        t0 = time.time()
        out = fn()
        return out, time.time() - t0

    noisy = [n for _, n, _ in test]
    score("noisy input", noisy, 0.0)

    # float: the official VoiceBank-DEMAND checkpoint, BatchNorm folded (exact; see fold_batchnorms)
    fp = fold_batchnorms(load_gtcrn("vctk"))
    y_fp, s = timed(lambda: enhance(fp, test))
    score("float (official checkpoint)", y_fp, s)

    variants = {}
    for tag, fm in (("int8", ()), ("mixed", MIXED)):
        t0 = time.time()
        variants[f"PTQ {tag}"] = ptq(copy.deepcopy(fp), calib, fm)
        print(f"PTQ {tag}: exported, calibrated on {len(calib)} utterances, converted in {time.time() - t0:.0f} s")
    if args.qat_steps:
        for tag, fm in (("int8", ()), ("mixed", MIXED)):
            t0 = time.time()
            print(f"QAT {tag}: fine-tuning on {len(train)} utterances")
            variants[f"QAT {tag}"] = qat(copy.deepcopy(fp), train, args.qat_steps, fm)
            print(f"QAT {tag}: {args.qat_steps} steps, converted in {time.time() - t0:.0f} s")
    print(f"mixed precision keeps these modules float: {', '.join(MIXED)}")

    stream_vs_offline = {}
    for name, q in variants.items():
        n_q = sum("quantize_per_tensor" in str(n.target) for n in q.graph.nodes)
        print(f"\n{name}: convert_pt2e graph with {n_q} quantize nodes")
        y_off, s = timed(lambda: enhance(q, test))
        score(f"{name}, offline", y_off, s)
        t0 = time.time()
        res = streamize(q, example_input(), time_dim=2)
        n_int8 = sum(st.dtype == torch.int8 for st in res.state_specs)
        print(f"  streamize: {time.time() - t0:.0f} s; min hop {res.min_hop} frame, lookahead "
              f"{res.analysis.analysis.lookahead:.0f}; {len(res.state_specs)} states ({n_int8} int8), "
              f"{res.analysis.keeping_bytes / 1024:.1f} KiB")
        y_st, s = timed(lambda: enhance(stream_fn(res, args.hop), test))
        score(f"{name}, streamed (hop {args.hop})", y_st, s)
        diff = [np.abs(a - b) for a, b in zip(y_off, y_st)]
        snr = [10 * math.log10((a ** 2).sum() / max((d ** 2).sum(), 1e-30)) for a, d in zip(y_off, diff)]
        stream_vs_offline[name] = {"max_abs": float(max(d.max() for d in diff)),
                                   "identical_utterances": int(sum(d.max() == 0 for d in diff)),
                                   "min_snr_db": float(min(snr)), "median_snr_db": float(np.median(snr))}
        print(f"  stream vs offline waveform: {stream_vs_offline[name]['identical_utterances']}/{len(test)} "
              f"utterances bit-identical, max |diff| {stream_vs_offline[name]['max_abs']:.2e}, "
              f"SNR median {stream_vs_offline[name]['median_snr_db']:.1f} dB, worst {stream_vs_offline[name]['min_snr_db']:.1f} dB")

    print("\n| model | PESQ | STOI | SI-SNR (dB) |\n|---|---|---|---|")
    print("| paper (GTCRN, VCTK-DEMAND)         | 2.87  | 0.940  |  18.83 |")
    print("\n".join(table))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"args": vars(args), "scores": rows, "stream_vs_offline": stream_vs_offline}, f, indent=2)


if __name__ == "__main__":
    with tee_report(os.path.join(OUT, "report.txt")):
        main()
