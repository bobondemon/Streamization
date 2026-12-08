"""Realistic composite models from speech processing."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import randn, register


@register("spectrogram_crnn", randn(2, 1, 48, 16), time_dim=2, tags={"speech", "2d", "rnn"})
def spectrogram_crnn():
    """Conv2d front-end on (B, 1, T, F) -> reshape -> GRU -> Linear (e.g. keyword spotting / VAD)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(1, 4, (3, 3), padding=(1, 1))
            self.p1 = nn.MaxPool2d((1, 2))
            self.c2 = nn.Conv2d(4, 8, (3, 3), stride=(2, 2), padding=(1, 1))
            self.bn = nn.BatchNorm2d(8)
            self.gru = nn.GRU(8 * 4, 16, batch_first=True)
            self.fc = nn.Linear(16, 3)

        def forward(self, x):                          # (B, 1, T, 16)
            y = torch.relu(self.c1(x))
            y = self.p1(y)                             # (B, 4, T, 8)
            y = torch.relu(self.bn(self.c2(y)))        # (B, 8, T/2, 4)
            B, C, T, Fq = y.shape
            y = y.permute(0, 2, 1, 3).reshape(B, T, C * Fq)
            y, _ = self.gru(y)
            return torch.log_softmax(self.fc(y), dim=-1)
    return M()


class TCNBlock(nn.Module):
    def __init__(self, c, h, k, d, causal):
        super().__init__()
        self.causal = causal
        self.pad = ((k - 1) * d, 0) if causal else ((k - 1) * d // 2, (k - 1) * d - (k - 1) * d // 2)
        self.in1x1 = nn.Conv1d(c, h, 1)
        self.prelu1 = nn.PReLU()
        self.bn1 = nn.BatchNorm1d(h)
        self.dw = nn.Conv1d(h, h, k, dilation=d, groups=h)
        self.prelu2 = nn.PReLU()
        self.bn2 = nn.BatchNorm1d(h)
        self.res = nn.Conv1d(h, c, 1)
        self.skip = nn.Conv1d(h, c, 1)

    def forward(self, x):
        y = self.bn1(self.prelu1(self.in1x1(x)))
        y = self.dw(F.pad(y, self.pad))
        y = self.bn2(self.prelu2(y))
        return x + self.res(y), self.skip(y)


@register("tasnet_like_separator", randn(1, 1, 160), tags={"speech", "convt", "causal"})
def tasnet_like_separator():
    """Conv encoder -> causal dilated TCN with mask -> transposed-conv decoder (Conv-TasNet style)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Conv1d(1, 8, 16, stride=8, bias=False)
            self.bottleneck = nn.Conv1d(8, 6, 1)
            self.blocks = nn.ModuleList([TCNBlock(6, 8, 3, d, causal=True) for d in (1, 2, 4)])
            self.mask = nn.Conv1d(6, 8, 1)
            self.dec = nn.ConvTranspose1d(8, 1, 16, stride=8, bias=False)

        def forward(self, x):
            w = torch.relu(self.enc(x))
            y = self.bottleneck(w)
            skip = 0
            for b in self.blocks:
                y, s = b(y)
                skip = skip + s
            m = torch.sigmoid(self.mask(torch.relu(skip)))
            return self.dec(w * m)
    return M()


@register("wavenet_gated", randn(1, 1, 80), tags={"speech", "causal"})
def wavenet_gated():
    class Layer(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.d = d
            self.f = nn.Conv1d(c, c, 2, dilation=d)
            self.g = nn.Conv1d(c, c, 2, dilation=d)
            self.r = nn.Conv1d(c, c, 1)
            self.s = nn.Conv1d(c, c, 1)

        def forward(self, x):
            y = F.pad(x, (self.d, 0))
            z = torch.tanh(self.f(y)) * torch.sigmoid(self.g(y))
            return x + self.r(z), self.s(z)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(1, 4, 1)
            self.layers = nn.ModuleList([Layer(4, d) for d in (1, 2, 4, 8)])
            self.out = nn.Conv1d(4, 1, 1)

        def forward(self, x):
            y = self.inp(x)
            skips = []
            for l in self.layers:
                y, s = l(y)
                skips.append(s)
            return self.out(torch.relu(sum(skips)))
    return M()


@register("enhancement_encoder_decoder", randn(1, 1, 40, 16), time_dim=2, tags={"speech", "2d", "convt", "rnn"})
def enhancement_encoder_decoder():
    """Conv2d encoder (stride on frequency), GRU bottleneck, ConvTranspose2d decoder with skips; non-causal in time."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = nn.Conv2d(1, 4, (3, 3), stride=(1, 2), padding=(1, 1))
            self.e2 = nn.Conv2d(4, 8, (3, 3), stride=(1, 2), padding=(1, 1))
            self.gru = nn.GRU(8 * 4, 8 * 4, batch_first=True)
            self.d2 = nn.ConvTranspose2d(16, 4, (3, 3), stride=(1, 2), padding=(1, 1), output_padding=(0, 1))
            self.d1 = nn.ConvTranspose2d(8, 1, (3, 3), stride=(1, 2), padding=(1, 1), output_padding=(0, 1))

        def forward(self, x):                           # (B, 1, T, 16)
            e1 = F.elu(self.e1(x))                      # (B, 4, T, 8)
            e2 = F.elu(self.e2(e1))                     # (B, 8, T, 4)
            B, C, T, Fq = e2.shape
            h = e2.permute(0, 2, 1, 3).reshape(B, T, C * Fq)
            h, _ = self.gru(h)
            h = h.reshape(B, T, C, Fq).permute(0, 2, 1, 3)
            d2 = F.elu(self.d2(torch.cat([h, e2], 1)))  # (B, 4, T, 8)
            d1 = self.d1(torch.cat([d2, e1], 1))        # (B, 1, T, 16)
            return torch.sigmoid(d1) * x
    return M()


@register("vad_time_first", randn(60, 2, 8), time_dim=0, batch_dim=1, tags={"speech", "rnn", "pool"})
def vad_time_first():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(8, 8, 5, padding=2)
            self.p = nn.AvgPool1d(2)
            self.g = nn.LSTM(8, 8)
            self.fc = nn.Linear(8, 1)

        def forward(self, x):                           # (T, B, C)
            y = self.p(torch.relu(self.c(x.permute(1, 2, 0))))   # (B, C, T/2)
            y, _ = self.g(y.permute(2, 0, 1))
            return torch.sigmoid(self.fc(y))            # (T/2, B, 1)
    return M()


@register("multi_rate_fusion", randn(1, 2, 96), tags={"speech", "sync", "upsample"})
def multi_rate_fusion():
    """Two analysis paths at different rates fused back at the input rate."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.fast = nn.Conv1d(2, 4, 3, padding=1)
            self.slow = nn.Conv1d(2, 4, 6, stride=4, padding=1)
            self.up = nn.Upsample(scale_factor=4)
            self.slow_t = nn.ConvTranspose1d(4, 4, 4, stride=4)
            self.mix = nn.Conv1d(12, 1, 3, padding=1)

        def forward(self, x):
            f = torch.relu(self.fast(x))
            s = torch.relu(self.slow(x))
            s_up = self.up(s)
            s_t = self.slow_t(s)
            return self.mix(torch.cat([f, s_up, s_t], 1))
    return M()


@register("dual_path_rnn", randn(2, 2, 24, 12), time_dim=2, tags={"speech", "2d", "rnn", "fold"})
def dual_path_rnn():
    """DPRNN block on (B, C, T, F): an intra-frame bidirectional LSTM over frequency with time folded into the batch,
    then an inter-frame GRU over time with frequency merged into the batch (DPCRN / GTCRN / LiSenNet pattern)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv2d(2, 8, (3, 3), padding=(1, 1))
            self.intra = nn.LSTM(8, 4, batch_first=True, bidirectional=True)
            self.intra_ln = nn.LayerNorm((12, 8))
            self.inter = nn.GRU(8, 8, batch_first=True)
            self.inter_ln = nn.LayerNorm((12, 8))
            self.out = nn.Conv2d(8, 2, 1)

        def forward(self, x):                           # (B, 2, T, F)
            y = self.inp(x).permute(0, 2, 3, 1)         # (B, T, F, C)
            B, T, Fq, C = y.shape
            h, _ = self.intra(y.reshape(B * T, Fq, C))  # (B*T, F, C): every frame on its own
            y = y + self.intra_ln(h.reshape(B, T, Fq, C))
            z = y.permute(0, 2, 1, 3).reshape(B * Fq, T, C)
            z, _ = self.inter(z)                        # (B*F, T, C): every frequency on its own
            z = z.reshape(B, Fq, -1, C).permute(0, 2, 1, 3)
            y = y + self.inter_ln(z)
            return self.out(y.permute(0, 3, 1, 2))      # (B, 2, T, F)
    return M()


@register("framewise_fold_flatten", randn(2, 30, 6, 4), time_dim=1, tags={"speech", "rnn", "fold"})
def framewise_fold_flatten():
    """Time folded into the batch with flatten(0, 1), a frame-wise bidirectional GRU and its final state, a folded
    reshape in between, unfolded with the batch size read from the input."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(4, 3, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(6, 4)

        def forward(self, x):                           # (B, T, F, C)
            f = x.flatten(0, 1)                         # (B*T, F, C)
            y, h = self.g(f)                            # y: (B*T, F, 6), h: (2, B*T, 3)
            gate = torch.sigmoid(h.transpose(0, 1).reshape(f.shape[0], 1, 6))
            y = self.fc(y * gate).reshape(f.shape[0], -1)   # (B*T, F*C)
            return y.view(x.shape[0], -1, 6, 4) + x
    return M()


@register("online_spatialnet_msa", randn(2, 6, 32, 4), time_dim=2, tags={"speech", "attention", "fold"})
def online_spatialnet_msa():
    """One layer of online SpatialNet with masked self-attention (oSpatialNet-MSA) on (B, F, T, C).

    Cross-band: time folded into the batch, (B*T, H, F), a conv along frequency and a grouped linear across
    frequencies (an einsum), every frame on its own. Narrow-band: frequency folded into the batch, (B*F, T, H),
    nn.MultiheadAttention's data path written out (fx cannot trace the module) with a causal band mask of W
    frames built from the length, then a causal T-ConvFFN whose GroupNorm normalises (H, F) per frame. The band
    must be passed without `is_causal=True`: with it, nn.MultiheadAttention drops the mask (tests/test_framewise.py).
    """
    H, heads, W, Fq = 8, 2, 5, 6

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Conv1d(4, H, 3)
            self.f_norm = nn.LayerNorm(H)
            self.fconv = nn.Conv1d(H, H, 3, padding="same", groups=2)
            self.squeeze = nn.Conv1d(H, 2, 1)
            self.full_w = nn.Parameter(torch.randn(2, Fq, Fq) / Fq ** 0.5)     # one F x F linear per group
            self.full_b = nn.Parameter(0.1 * torch.randn(2, Fq))
            self.unsqueeze = nn.Conv1d(2, H, 1)
            self.norm_mhsa = nn.LayerNorm(H)
            self.in_proj = nn.Linear(H, 3 * H)
            self.out_proj = nn.Linear(H, H)
            self.ffn_in = nn.Conv1d(H, 2 * H, 1)
            self.tconv = nn.Conv1d(2 * H, 2 * H, 3, groups=4)
            self.gn = nn.GroupNorm(4, 2 * H)
            self.ffn_out = nn.Conv1d(2 * H, H, 1)
            self.dec = nn.Linear(H, 2)

        def forward(self, x):                                   # (B, F, T, C)
            B, Fq_, T, C = x.shape
            x = self.enc(F.pad(x.reshape(B * Fq_, T, C).transpose(1, 2), (2, 0)))   # causal encoder over time
            x = x.transpose(1, 2).reshape(B, Fq_, T, H)
            # cross-band: (B*T, H, F), every frame on its own
            y = x.permute(0, 2, 3, 1).reshape(B * T, H, Fq_)
            y = self.fconv(self.f_norm(y.transpose(1, 2)).transpose(1, 2))
            x = x + y.reshape(B, T, H, Fq_).permute(0, 3, 1, 2)
            y = self.squeeze(x.permute(0, 2, 3, 1).reshape(B * T, H, Fq_))          # (B*T, 2, F)
            y = self.unsqueeze(torch.einsum("...gf,gkf->...gk", y, self.full_w) + self.full_b)
            x = x + y.reshape(B, T, H, Fq_).permute(0, 3, 1, 2)
            # narrow-band masked self-attention: (B*F, T, H), frame i attends to frames i-W+1 .. i
            y = self.norm_mhsa(x).reshape(B * Fq_, T, H)
            q, k, v = self.in_proj(y).unflatten(-1, (3, heads, H // heads)).permute(2, 0, 3, 1, 4)
            i = torch.arange(T, device=x.device)
            rel = i[:, None] - i[None, :]
            mask = torch.where((rel >= 0) * (rel < W), 0.0, float("-inf")).to(x.dtype)   # a bool mul, as in NBSS
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B * Fq_, T, H)
            x = x + self.out_proj(o).reshape(B, Fq_, T, H)
            # T-ConvFFN: causal conv over time, GroupNorm over (H, F) of each frame
            y = F.silu(self.ffn_in(x.reshape(B * Fq_, T, H).transpose(1, 2)))       # (B*F, 2H, T)
            y = F.silu(self.tconv(F.pad(y, (2, 0))))
            y = y.reshape(B, Fq_, -1, T).transpose(1, 3).reshape(B * T, -1, Fq_)    # (B*T, 2H, F)
            y = self.gn(y).reshape(B, T, -1, Fq_).transpose(1, 3).reshape(B * Fq_, -1, T)
            y = self.ffn_out(F.silu(y))
            x = x + y.reshape(B, Fq_, H, T).transpose(2, 3)
            return self.dec(x)                                  # (B, F, T, 2)
    return M()
