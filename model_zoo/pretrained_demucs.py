"""Pre-trained Demucs speech enhancement (facebookresearch/denoiser, `dns48`) adapted for streamization.

The original `Demucs.forward` has three pieces that cannot be streamed as written:
  * utterance-level normalisation (`std` over the whole signal) -> done outside by the caller;
  * `F.pad(x, (0, valid_length(L) - L))` + `x[..., :L]`             -> the model is used at valid lengths only
    (L = 85 + 256 k for dns48), so both are identities and are dropped;
  * sinc resampling `upsample2` / `downsample2` written with `stack` / strided views -> rewritten as an exactly
    equivalent ConvTranspose1d / Conv1d with a fixed kernel (verified to ~1e-6 in tests/test_pretrained_demucs_dns48.py).
Everything else (encoder convs + GLU, unidirectional LSTM, decoder transposed convs, skip connections) is reused
from the pre-trained module unchanged, so `DemucsStreamable` == the original model on valid-length inputs.

Weights (71 MB) are downloaded by `denoiser.pretrained.dns48()` into torch hub's cache; the zoo entry is skipped
when the `denoiser` package or the download is unavailable.
"""
import math

import torch
import torch.nn as nn

from . import ZooUnavailable, register

DNS48_PERIOD = 256           # valid lengths are 85 + 256 k samples (16 kHz)
DNS48_VALID_OFFSET = 85


def valid_length(n: int, period: int = DNS48_PERIOD, offset: int = DNS48_VALID_OFFSET) -> int:
    """Smallest valid dns48 input length >= n."""
    k = max(0, math.ceil((n - offset) / period))
    return offset + k * period


def _sinc(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t == 0, torch.ones_like(t), torch.sin(t) / t)


def _sinc_kernel(zeros: int = 56) -> torch.Tensor:
    """The windowed-sinc half-band kernel used by denoiser.resample (length 2*zeros)."""
    win = torch.hann_window(4 * zeros + 1, periodic=False)
    winodd = win[1::2]
    t = torch.linspace(-zeros + 0.5, zeros - 0.5, 2 * zeros) * math.pi
    return _sinc(t) * winodd


class SincUpsample2(nn.Module):
    """== denoiser.resample.upsample2 (mono): zero-stuff + sinc interpolation as a ConvTranspose1d."""

    def __init__(self, zeros: int = 56):
        super().__init__()
        w = _sinc_kernel(zeros)
        K = 4 * zeros - 1
        wt = torch.zeros(K)
        wt[2 * zeros - 1] = 1.0                       # the original samples pass through
        for k in range(2 * zeros):
            wt[2 * (2 * zeros - 1) - 2 * k] = w[k]    # interpolated samples in between
        self.conv = nn.ConvTranspose1d(1, 1, K, stride=2, padding=2 * zeros - 1, output_padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(wt.view(1, 1, K))
        self.conv.weight.requires_grad_(False)

    def forward(self, x):
        return self.conv(x)


class SincDownsample2(nn.Module):
    """== denoiser.resample.downsample2 (mono, even length): even samples + sinc-filtered odd samples, x0.5."""

    def __init__(self, zeros: int = 56):
        super().__init__()
        w = _sinc_kernel(zeros)
        K = 4 * zeros - 1
        wc = torch.zeros(K)
        wc[2 * zeros - 1] = 1.0
        for k in range(2 * zeros):
            wc[2 * k] = w[k]
        self.conv = nn.Conv1d(1, 1, K, stride=2, padding=2 * zeros - 1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(0.5 * wc.view(1, 1, K))
        self.conv.weight.requires_grad_(False)

    def forward(self, x):
        return self.conv(x)


class DemucsStreamable(nn.Module):
    """Demucs core on an already-normalised mono signal of valid length: (B, 1, T) -> (B, 1, T)."""

    def __init__(self, demucs: nn.Module):
        super().__init__()
        if not demucs.causal or demucs.chin != 1 or demucs.chout != 1:
            raise ValueError("only causal mono Demucs models are supported")
        n_res = int(round(math.log2(demucs.resample)))
        self.up = nn.ModuleList([SincUpsample2() for _ in range(n_res)])
        self.down = nn.ModuleList([SincDownsample2() for _ in range(n_res)])
        self.encoder = demucs.encoder
        self.decoder = demucs.decoder
        self.lstm = demucs.lstm
        self.floor = demucs.floor

    def forward(self, x):
        for up in self.up:
            x = up(x)
        skips = []
        for encode in self.encoder:
            x = encode(x)
            skips.append(x)
        x = x.permute(2, 0, 1)
        x, _ = self.lstm(x)
        x = x.permute(1, 2, 0)
        for decode in self.decoder:
            x = x + skips.pop(-1)
            x = decode(x)
        for down in self.down:
            x = down(x)
        return x

    # helpers mirroring the original forward's normalisation
    def normalise(self, x):
        std = x.mean(dim=1, keepdim=True).std(dim=-1, keepdim=True)
        return x / (self.floor + std), std


def load_dns48() -> nn.Module:
    try:
        from denoiser import pretrained
    except ImportError as e:
        raise ZooUnavailable(f"denoiser package not installed ({e}); `uv pip install --no-deps denoiser`")
    try:
        demucs = pretrained.dns48().eval()
    except Exception as e:  # no network / download failure
        raise ZooUnavailable(f"could not load dns48 weights: {type(e).__name__}: {e}")
    return DemucsStreamable(demucs).eval()


@register("demucs_dns48_pretrained", lambda: torch.randn(1, 1, valid_length(800)), tags={"pretrained", "speech", "convt", "rnn"},
          hops=[DNS48_PERIOD, 2 * DNS48_PERIOD, DNS48_PERIOD + 1, valid_length(800)], length_step=DNS48_PERIOD)
def demucs_dns48_pretrained():
    return load_dns48()
