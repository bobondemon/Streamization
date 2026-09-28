"""Pre-trained GTCRN speech enhancement (Rong et al., ICASSP 2024; github.com/Xiaobin-Rong/gtcrn) for streamization.

GTCRN is an STFT-domain model: (B, 257, T, 2) noisy spectrum -> (B, 257, T, 2) enhanced spectrum, one time step per
STFT frame (n_fft 512, hop 256, sqrt-Hann at 16 kHz). The STFT / iSTFT stay outside, done by the caller.

`GTCRNStreamable` re-declares the architecture of the official `gtcrn.py` with the same module / parameter names, so
the published checkpoint loads into it unchanged. Only the pieces the streamizer cannot trace are rewritten, each
one exactly:
  * `SFE`: `nn.Unfold((1,3))` over frequency              -> a fixed one-hot depthwise Conv2d (1,3) over frequency;
  * `torch.chunk` of channels / RNN features             -> slicing with the static half-size;
  * `einops.rearrange` in the channel shuffle            -> stack / transpose / flatten;
  * `GRNN`'s zero h0 built from `x.shape[0]`             -> `h=None` (the same zeros inside nn.GRU).
Everything else is kept as written -- in particular the dual-path RNN, whose intra-frame bidirectional GRU runs
over frequency with time folded into the batch dim, `(B, T, F, C) -> (B*T, F, C)`. That is frame-wise, so it
streams with no delay; the streamizer tracks the folded axis (see registry/handlers/shape.py).

The code, the DNS3 checkpoint (0.6 MB) and the authors' hand-written streaming model (`stream/`) are fetched from
the repository at a pinned commit into torch hub's cache; the zoo entry is skipped when the download fails.
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ZooUnavailable, register

GTCRN_COMMIT = "502ebfab64da7c4a9af78dcb9c6ceef1ebb01c73"
GTCRN_URL = f"https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/{GTCRN_COMMIT}/"
GTCRN_FILES = ("gtcrn.py", "checkpoints/model_trained_on_dns3.tar", "checkpoints/model_trained_on_vctk.tar",
               "stream/gtcrn_stream.py", "stream/modules/__init__.py", "stream/modules/convolution.py",
               "stream/modules/convert.py")
CHECKPOINTS = {"dns3": "model_trained_on_dns3.tar", "vctk": "model_trained_on_vctk.tar"}
N_FFT, HOP = 512, 256           # the STFT the checkpoint was trained with (16 kHz)
N_FREQ = N_FFT // 2 + 1


def stft(x: torch.Tensor) -> torch.Tensor:
    """(B, N) waveform -> (B, 257, T, 2), as in the official infer.py."""
    window = torch.hann_window(N_FFT, dtype=x.dtype).pow(0.5)
    return torch.view_as_real(torch.stft(x, N_FFT, HOP, N_FFT, window, return_complex=True))


def istft(spec: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(N_FFT, dtype=spec.dtype).pow(0.5)
    return torch.istft(torch.view_as_complex(spec.contiguous()), N_FFT, HOP, N_FFT, window)


class ERB(nn.Module):
    """ERB band merge / split; the (fixed) filter banks come with the checkpoint."""

    def __init__(self, erb_subband_1=65, erb_subband_2=64, nfft=N_FFT):
        super().__init__()
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)

    def bm(self, x):
        """x: (B,C,T,F)"""
        x_low = x[..., :self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1:])
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_erb):
        """x: (B,C,T,F_erb)"""
        x_erb_low = x_erb[..., :self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1:])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)


class SFE(nn.Module):
    """Subband Feature Extraction: == nn.Unfold((1,k), padding=(0,k//2)) + reshape, as a one-hot depthwise conv."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        w = torch.zeros(channels * kernel_size, 1, 1, kernel_size)
        for c in range(channels):
            for j in range(kernel_size):
                w[c * kernel_size + j, 0, 0, j] = 1.0      # unfold's channel order is c*k + j
        self.register_buffer("weight", w, persistent=False)
        self.channels, self.padding = channels, (kernel_size - 1) // 2

    def forward(self, x):
        """x: (B,C,T,F)"""
        return F.conv2d(x, self.weight, padding=(0, self.padding), groups=self.channels)


class TRA(nn.Module):
    """Temporal Recurrent Attention"""

    def __init__(self, channels):
        super().__init__()
        self.att_gru = nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.att_fc = nn.Linear(channels * 2, channels)
        self.att_act = nn.Sigmoid()

    def forward(self, x):
        """x: (B,C,T,F)"""
        zt = torch.mean(x.pow(2), dim=-1)  # (B,C,T)
        at = self.att_gru(zt.transpose(1, 2))[0]
        at = self.att_fc(at).transpose(1, 2)
        at = self.att_act(at)
        At = at[..., None]  # (B,C,T,1)
        return x * At


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups=1, use_deconv=False, is_last=False):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.conv = conv_module(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Tanh() if is_last else nn.PReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class GTConvBlock(nn.Module):
    """Group Temporal Convolution"""

    def __init__(self, in_channels, hidden_channels, kernel_size, stride, padding, dilation, use_deconv=False):
        super().__init__()
        self.half = in_channels // 2
        self.pad_size = (kernel_size[0] - 1) * dilation[0]
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d

        self.sfe = SFE(in_channels // 2, kernel_size=3)

        self.point_conv1 = conv_module(in_channels // 2 * 3, hidden_channels, 1)
        self.point_bn1 = nn.BatchNorm2d(hidden_channels)
        self.point_act = nn.PReLU()

        self.depth_conv = conv_module(hidden_channels, hidden_channels, kernel_size, stride=stride, padding=padding,
                                      dilation=dilation, groups=hidden_channels)
        self.depth_bn = nn.BatchNorm2d(hidden_channels)
        self.depth_act = nn.PReLU()

        self.point_conv2 = conv_module(hidden_channels, in_channels // 2, 1)
        self.point_bn2 = nn.BatchNorm2d(in_channels // 2)

        self.tra = TRA(in_channels // 2)

    def shuffle(self, x1, x2):
        """x1, x2: (B,C,T,F) -> (B,2C,T,F), channels interleaved x1[0], x2[0], x1[1], ..."""
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()  # (B,C,2,T,F)
        return x.flatten(1, 2)

    def forward(self, x):
        """x: (B, C, T, F)"""
        x1, x2 = x[:, :self.half], x[:, self.half:]

        x1 = self.sfe(x1)
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1)))
        h1 = F.pad(h1, [0, 0, self.pad_size, 0])
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))
        h1 = self.point_bn2(self.point_conv2(h1))

        h1 = self.tra(h1)

        return self.shuffle(h1, x2)


class GRNN(nn.Module):
    """Grouped RNN"""

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True, bidirectional=False):
        super().__init__()
        self.half = input_size // 2
        self.rnn1 = nn.GRU(input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional)
        self.rnn2 = nn.GRU(input_size // 2, hidden_size // 2, num_layers, batch_first=batch_first, bidirectional=bidirectional)

    def forward(self, x):
        """x: (B, seq_length, input_size)"""
        y1 = self.rnn1(x[..., :self.half])[0]
        y2 = self.rnn2(x[..., self.half:])[0]
        return torch.cat([y1, y2], dim=-1)


class DPGRNN(nn.Module):
    """Grouped Dual-path RNN"""

    def __init__(self, input_size, width, hidden_size):
        super().__init__()
        self.width = width
        self.hidden_size = hidden_size

        self.intra_rnn = GRNN(input_size=input_size, hidden_size=hidden_size // 2, bidirectional=True)
        self.intra_fc = nn.Linear(hidden_size, hidden_size)
        self.intra_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size, bidirectional=False)
        self.inter_fc = nn.Linear(hidden_size, hidden_size)
        self.inter_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

    def forward(self, x):
        """x: (B, C, T, F)"""
        ## Intra RNN: over frequency, every frame on its own (time folded into the batch)
        x = x.permute(0, 2, 3, 1)  # (B,T,F,C)
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])  # (B*T,F,C)
        intra_x = self.intra_rnn(intra_x)  # (B*T,F,C)
        intra_x = self.intra_fc(intra_x)      # (B*T,F,C)
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.hidden_size)  # (B,T,F,C)
        intra_x = self.intra_ln(intra_x)
        intra_out = torch.add(x, intra_x)

        ## Inter RNN: over time, every frequency on its own
        x = intra_out.permute(0, 2, 1, 3)  # (B,F,T,C)
        inter_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        inter_x = self.inter_rnn(inter_x)  # (B*F,T,C)
        inter_x = self.inter_fc(inter_x)      # (B*F,T,C)
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.hidden_size)  # (B,F,T,C)
        inter_x = inter_x.permute(0, 2, 1, 3)   # (B,T,F,C)
        inter_x = self.inter_ln(inter_x)
        inter_out = torch.add(intra_out, inter_x)

        return inter_out.permute(0, 3, 1, 2)  # (B,C,T,F)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.en_convs = nn.ModuleList([
            ConvBlock(3 * 3, 16, (1, 5), stride=(1, 2), padding=(0, 2), use_deconv=False, is_last=False),
            ConvBlock(16, 16, (1, 5), stride=(1, 2), padding=(0, 2), groups=2, use_deconv=False, is_last=False),
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1), use_deconv=False),
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(2, 1), use_deconv=False),
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(5, 1), use_deconv=False),
        ])

    def forward(self, x):
        en_outs = []
        for conv in self.en_convs:
            x = conv(x)
            en_outs.append(x)
        return x, en_outs


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.de_convs = nn.ModuleList([
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(2 * 5, 1), dilation=(5, 1), use_deconv=True),
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(2 * 2, 1), dilation=(2, 1), use_deconv=True),
            GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(2 * 1, 1), dilation=(1, 1), use_deconv=True),
            ConvBlock(16, 16, (1, 5), stride=(1, 2), padding=(0, 2), groups=2, use_deconv=True, is_last=False),
            ConvBlock(16, 2, (1, 5), stride=(1, 2), padding=(0, 2), use_deconv=True, is_last=True),
        ])

    def forward(self, x, en_outs):
        n = len(self.de_convs)
        for i, conv in enumerate(self.de_convs):
            x = conv(x + en_outs[n - 1 - i])
        return x


class Mask(nn.Module):
    """Complex Ratio Mask"""

    def forward(self, mask, spec):
        s_real = spec[:, 0] * mask[:, 0] - spec[:, 1] * mask[:, 1]
        s_imag = spec[:, 1] * mask[:, 0] + spec[:, 0] * mask[:, 1]
        return torch.stack([s_real, s_imag], dim=1)  # (B,2,T,F)


class Features(nn.Module):
    """(B, F, T, 2) spectrum -> (B, 3, T, F) = (|X|, Re, Im). Its own module so a quantizer can address it by name."""

    def forward(self, spec):
        spec_real = spec[..., 0].permute(0, 2, 1)
        spec_imag = spec[..., 1].permute(0, 2, 1)
        spec_mag = torch.sqrt(spec_real ** 2 + spec_imag ** 2 + 1e-12)
        return torch.stack([spec_mag, spec_real, spec_imag], dim=1)  # (B,3,T,257)


class GTCRNStreamable(nn.Module):
    """GTCRN on an STFT: (B, 257, T, 2) -> (B, 257, T, 2), time on dim 2. == the official GTCRN.forward."""

    def __init__(self):
        super().__init__()
        self.feat = Features()
        self.erb = ERB(65, 64)
        self.sfe = SFE(3, 3)
        self.encoder = Encoder()
        self.dpgrnn1 = DPGRNN(16, 33, 16)
        self.dpgrnn2 = DPGRNN(16, 33, 16)
        self.decoder = Decoder()
        self.mask = Mask()

    def forward(self, spec):
        """spec: (B, F, T, 2)"""
        feat = self.feat(spec)    # (B,3,T,257)
        feat = self.erb.bm(feat)  # (B,3,T,129)
        feat = self.sfe(feat)     # (B,9,T,129)

        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn1(feat)  # (B,16,T,33)
        feat = self.dpgrnn2(feat)  # (B,16,T,33)
        m_feat = self.decoder(feat, en_outs)

        m = self.erb.bs(m_feat)
        spec_enh = self.mask(m, spec.permute(0, 3, 2, 1))  # (B,2,T,F)
        return spec_enh.permute(0, 3, 2, 1)  # (B,F,T,2)


# --------------------------------------------------------------------------------------
# download / load
# --------------------------------------------------------------------------------------


def gtcrn_dir() -> str:
    """The pinned upstream files in torch hub's cache (downloaded on first use)."""
    root = os.path.join(torch.hub.get_dir(), "gtcrn", GTCRN_COMMIT)
    for f in GTCRN_FILES:
        dst = os.path.join(root, f)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                torch.hub.download_url_to_file(GTCRN_URL + f, dst, progress=False)
            except Exception as e:  # no network / download failure
                raise ZooUnavailable(f"could not download GTCRN '{f}': {type(e).__name__}: {e}")
    return root


def load_state_dict(checkpoint: str = "dns3") -> dict:
    """The official weights: "dns3" (DNS Challenge 3) or "vctk" (VoiceBank-DEMAND)."""
    return torch.load(os.path.join(gtcrn_dir(), "checkpoints", CHECKPOINTS[checkpoint]), map_location="cpu")["model"]


def load_gtcrn(checkpoint: str = "dns3") -> nn.Module:
    m = GTCRNStreamable()
    m.load_state_dict(load_state_dict(checkpoint))
    return m.eval()


@torch.no_grad()
def _fold_bn(conv: nn.Module, bn: nn.BatchNorm2d) -> None:
    """conv <- bn(conv(.)) in eval mode, for Conv2d and (grouped) ConvTranspose2d alike."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)              # per output channel
    w = conv.weight
    if isinstance(conv, nn.ConvTranspose2d):                             # (Cin, Cout/g, kh, kw): out channel g*Cout/g + j
        g = conv.groups
        cin, cog = w.shape[0], w.shape[1]
        w.copy_((w.view(g, cin // g, cog, *w.shape[2:]) * scale.view(g, 1, cog, 1, 1)).view_as(w))
    else:                                                                # (Cout, Cin/g, kh, kw)
        w.mul_(scale.view(-1, 1, 1, 1))
    bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    conv.bias = nn.Parameter((bias - bn.running_mean) * scale + bn.bias)


def fold_batchnorms(model: nn.Module) -> nn.Module:
    """Fold every BatchNorm2d of a GTCRNStreamable into the conv before it, in place (exact in eval mode).

    What a deployment does anyway -- and what PT2E would do in prepare_pt2e, except that its conv-BN fusion
    (torch.nn.utils.fusion.fuse_conv_bn_weights, torch 2.13) reshapes the BN scale for a *grouped*
    transposed conv as if it had one group, and GTCRN's decoder has ConvTranspose2d(16, 16, groups=2) + BN.
    """
    pairs = []
    for m in model.modules():
        if isinstance(m, ConvBlock):
            pairs.append((m, "conv", "bn"))
        elif isinstance(m, GTConvBlock):
            pairs += [(m, "point_conv1", "point_bn1"), (m, "depth_conv", "depth_bn"), (m, "point_conv2", "point_bn2")]
    for owner, conv, bn in pairs:
        _fold_bn(getattr(owner, conv), getattr(owner, bn))
        setattr(owner, bn, nn.Identity())
    return model


def import_upstream(relpath: str, name: str):
    """Import one of the pinned upstream modules (they need `einops`, the `gtcrn` extra); the zoo model does not."""
    path = os.path.join(gtcrn_dir(), relpath)
    extra = os.path.dirname(path)
    sys.path.insert(0, extra)                # gtcrn_stream.py does `from modules.convolution import ...`
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except ImportError as e:
        raise ZooUnavailable(f"upstream GTCRN code needs {e.name} ({e}); `uv sync --all-extras` (the `gtcrn` extra)")
    finally:
        sys.path.remove(extra)
    return mod


@register("gtcrn_dns3_pretrained", lambda: torch.randn(1, N_FREQ, 40, 2), time_dim=2,
          tags={"pretrained", "speech", "2d", "convt", "rnn"}, hops=[1, 3, 16, 40])
def gtcrn_dns3_pretrained():
    return load_gtcrn()
