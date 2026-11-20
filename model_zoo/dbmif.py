"""DBMIF (air/bone-conduction speech enhancement, arXiv 2603.02877) backbone, structure-faithful port.

Source: https://github.com/wyl516w/dbmif (module/model/generator/tri_generator.py and module/model/module/*),
config config/model_config/DBMIF.yaml. Random weights, reduced widths; only the streamization behaviour is exercised.

The original is non-causal and uses a few ops the tool rejects. `dbmif_stream` swaps exactly those:
  - padding_mode="reflect" convs           -> zeros padding
  - AdaptiveAvgPool1d(1) in channel attn   -> causal moving average (F.pad left + AvgPool1d); `dbmif_stream_cumulative`:
                                              CumulativeMean (running mean)
  - GroupNorm(1, C) in the DEQ fusion block-> per-frame LayerNorm over channels; `dbmif_stream_cumulative`: CumulativeLayerNorm
  - DEQ Anderson/Broyden fixed-point solve -> K weight-tied iterations, unrolled
  - two inputs (ac, bc)                    -> one (B, 2, T) tensor, split by channel slice
  - pad_tensor / restore_tensor            -> caller supplies L = 256 * n - PQMF kernel
`dbmif_orig_*` entries keep one original op each and must be rejected.
All six are tagged `no_export`: torch.export cannot solve the dynamic-length constraint of the stride 2*4*8 chain
(sympy NotImplementedError on `(x/4)//2`), so tests/test_export.py skips them.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import CumulativeLayerNorm, CumulativeMean, ExponentialMovingAverage, UnsupportedOpError

from . import randn, register

M, PQMF_K = 4, 32          # PQMF bands, kernel size (yaml: m, n)
PA = PB = 4                # bands fed to the generator per modality (yaml: pa, pb)
STRIDES = [2, 4, 8]
MULTIPLE = M * math.prod(STRIDES)   # 256 samples per latent frame
GAP_WIN = 16               # causal moving-average window replacing the global average pool
DEQ_ITERS = 3


class PQMF(nn.Module):
    def __init__(self, m=M, k=PQMF_K, beta=9):
        super().__init__()
        self.m, self.k = m, k
        n = torch.arange(k, dtype=torch.double) - (k - 1) / 2
        cutoff = 1 / (2 * m)
        proto = cutoff * torch.special.sinc(cutoff * n) * torch.kaiser_window(k, periodic=False, beta=beta, dtype=torch.double)
        aw, sw = torch.zeros(m, 1, k), torch.zeros(m, 1, k)
        for i in range(m):
            phase = (2 * i + 1) * math.pi / 2 / m * n
            sign = (-1) ** i * math.pi / 4
            aw[i, 0] = (2 * torch.flip(proto * torch.cos(phase + sign), [0])).float()
            sw[i, 0] = (m * 2 * proto * torch.cos(phase - sign)).float()
        self.register_buffer("analysis_w", aw)
        self.register_buffer("synthesis_w", sw)

    def analysis(self, x, bands):
        return F.conv1d(x, self.analysis_w[:bands], stride=self.m, padding=self.k - 1)

    def synthesis(self, z):
        return F.conv_transpose1d(z, self.synthesis_w, stride=self.m, padding=self.k - 1, output_padding=self.m - 2, groups=self.m)


class Cfg:
    """Which op to use. gap: `causal` moving average | `cummean` running mean | `ema` exponential moving average | `adaptive` (the original, rejected).
    norm: `layer` per-frame LayerNorm | `cln` cumulative LayerNorm | `group` GroupNorm (the original, rejected)."""

    def __init__(self, pad_mode="zeros", gap="causal", norm="layer"):
        self.pad_mode, self.gap, self.norm = pad_mode, gap, norm


def wn(conv):
    return nn.utils.parametrizations.weight_norm(conv)


class CausalAvg(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w
        self.pool = nn.AvgPool1d(w, stride=1)

    def forward(self, x):
        return self.pool(F.pad(x, (self.w - 1, 0)))


class ChannelAttention(nn.Module):
    """fusion/ChannelAttention.py: tanh(local(x) + global(x))."""

    def __init__(self, c, inter, cfg):
        super().__init__()
        self.local_att = nn.Sequential(nn.Conv1d(c, inter, 1), nn.BatchNorm1d(inter), nn.LeakyReLU(),
                                       nn.Conv1d(inter, c, 1), nn.BatchNorm1d(c))
        pool = {"adaptive": lambda: nn.AdaptiveAvgPool1d(1), "cummean": CumulativeMean,
                "ema": lambda: ExponentialMovingAverage(0.05),
                "causal": lambda: CausalAvg(GAP_WIN)}[cfg.gap]()
        self.global_att = nn.Sequential(pool, nn.Conv1d(c, inter, 1), nn.BatchNorm1d(inter), nn.LeakyReLU(),
                                        nn.Conv1d(inter, c, 1), nn.BatchNorm1d(c))

    def forward(self, x):
        return torch.tanh(self.local_att(x) + self.global_att(x))


class MSCAM(nn.Module):
    def __init__(self, c, inter, cfg):
        super().__init__()
        self.att = ChannelAttention(c, inter, cfg)

    def forward(self, x):
        return x * self.att(x)


class DIAF(nn.Module):
    """DeepIterativeAttentionalFeatureFusion: 3 attention refinements of the ac/bc soft selection."""

    def __init__(self, c, cfg, times=3):
        super().__init__()
        self.att = nn.ModuleList([ChannelAttention(c, int(c ** 0.5), cfg) for _ in range(times)])

    def forward(self, a, b):
        x = a + b
        for att in self.att:
            alpha = att(x)
            x = alpha * a + (1 - alpha) * b
        return x


class GateSide(nn.Module):
    """out = tanh(base(x) * sigmoid(gate(y)))"""

    def __init__(self, cx, cy, cout, k, cfg):
        super().__init__()
        self.base = nn.Conv1d(cx, cout, k, padding=k // 2, bias=False)
        self.gate = nn.Conv1d(cy, cout, k, padding=k // 2, bias=False)

    def forward(self, x, y):
        return torch.tanh(self.base(x) * torch.sigmoid(self.gate(y)))


class TripleGateFusion(nn.Module):
    """fusion method `gateconv`: (ac, bc, fu) <-> each other through fu."""

    def __init__(self, cin, cout, k, cfg):
        super().__init__()
        self.ac = nn.ModuleList([GateSide(cin, cin, cout, k, cfg), GateSide(cin, cin, cout, k, cfg)])
        self.bc = nn.ModuleList([GateSide(cin, cin, cout, k, cfg), GateSide(cin, cin, cout, k, cfg)])

    def forward(self, xs):
        ac, bc, fu = xs
        new_ac, f1 = self.ac[0](ac, fu), self.ac[1](fu, ac)
        new_bc, f2 = self.bc[0](bc, fu), self.bc[1](fu, bc)
        return [new_ac, new_bc, f1 + f2]


class ResidualUnit(nn.Module):
    def __init__(self, c, act, dilation, cfg):
        super().__init__()
        self.dilated = wn(nn.Conv1d(c, c, 3, dilation=dilation, padding="same", bias=False, padding_mode=cfg.pad_mode))
        self.pointwise = wn(nn.Conv1d(c, c, 1, padding="same", bias=False, padding_mode=cfg.pad_mode))
        self.act = act

    def forward(self, x):
        return x + self.act(self.pointwise(self.dilated(x)))


class ResidualBlock(nn.Module):
    def __init__(self, c, act, cfg, layers=3):
        super().__init__()
        self.units = nn.ModuleList([ResidualUnit(c, act, 3 ** i, cfg) for i in range(layers)])

    def forward(self, x):
        for u in self.units:
            x = u(x)
        return x


class EncBlock(nn.Module):
    def __init__(self, cin, cout, stride, act, cfg):
        super().__init__()
        self.act = act
        self.block = ResidualBlock(cin, act, cfg)
        self.conv = wn(nn.Conv1d(cin, cout, 2 * stride, stride=stride, padding=stride - 1, bias=False, padding_mode=cfg.pad_mode))

    def forward(self, x):
        return self.conv(self.block(self.act(x)))


class DecBlock(nn.Module):
    def __init__(self, cin, cout, stride, act, cfg):
        super().__init__()
        self.act = act
        self.conv_trans = wn(nn.ConvTranspose1d(cin, cout, 2 * stride, stride=stride, padding=stride // 2, bias=False))
        self.block = ResidualBlock(cout, act, cfg)

    def forward(self, x):
        return self.block(self.act(self.conv_trans(x)))


class GateAttBridge(nn.Module):
    """bridge `skip` + fusion `gateatt`: channel-wise (not time) mean for the global term; cat [decoder, gated encoder]."""

    def __init__(self, c):
        super().__init__()
        self.conv_local = nn.Conv1d(c, c, 1)
        self.conv_global = nn.Conv1d(1, 1, 1)
        self.pwconv = nn.Conv1d(c, c, 1)

    def forward(self, enc, dec):
        s = enc + dec
        att = torch.sigmoid(self.conv_local(s) + self.conv_global(torch.mean(s, dim=1, keepdim=True)))
        return torch.cat([dec, self.pwconv(att * enc)], dim=1)


class MiddleGatedAddBlock(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, k, padding="same", bias=False)
        self.conv2 = nn.Conv1d(c, c, k, padding="same", bias=False)
        self.bn2 = nn.BatchNorm1d(c)
        self.conv3 = nn.Conv1d(c, c, k, padding="same", bias=False)
        self.bn3 = nn.BatchNorm1d(c)

    def forward(self, x, inj):
        out = torch.sigmoid(self.conv1(x)) * inj
        out = self.conv2(self.bn2(out)) + inj
        return torch.tanh(self.conv3(self.bn3(out)))


class ChannelLayerNorm(nn.Module):
    """Per-frame normalisation over channels: the causal stand-in for GroupNorm(1, C)."""

    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class DEQFusionBlock(nn.Module):
    def __init__(self, c, k, cfg):
        super().__init__()
        self.gate = nn.Conv1d(c, c, k, padding="same", bias=False)
        self.fuse = nn.Conv1d(c, c, k, padding="same", bias=False)
        self.norm = {"group": lambda: nn.GroupNorm(1, c), "cln": lambda: CumulativeLayerNorm(c),
                     "layer": lambda: ChannelLayerNorm(c)}[cfg.norm]()

    def forward(self, x, injections, residual):
        feats = [x * self.gate(inj + x) for inj in injections]
        out = self.fuse(torch.stack(feats, dim=0).sum(dim=0)) + residual
        return self.norm(F.leaky_relu(out, 0.01))


class UnrolledDEQ(nn.Module):
    """DEQEQFusionBlock with the Anderson/Broyden solve replaced by DEQ_ITERS weight-tied iterations."""

    def __init__(self, c, k, cfg, iters=DEQ_ITERS):
        super().__init__()
        self.iters = iters
        self.blocks = nn.ModuleList([MiddleGatedAddBlock(c, k) for _ in range(2)])
        self.fusion = DEQFusionBlock(c, k, cfg)

    def forward(self, xs):
        z = [x * 0.0 for x in xs]       # torch.zeros_like has no handler in the tool
        for _ in range(self.iters):
            outs = [self.blocks[i](z[i], xs[i]) for i in range(2)]
            z = outs + [self.fusion(z[2], outs, xs[2])]
        return z


class TripleAutoFusion(nn.Module):
    def __init__(self, cin, cmid, cout, k, cfg):
        super().__init__()
        self.front = nn.ModuleList([nn.Conv1d(cin, cmid, 1, bias=False) for _ in range(3)])
        self.deq = UnrolledDEQ(cmid, k, cfg)
        self.back = nn.ModuleList([nn.Conv1d(cmid, cout, 1, bias=False) for _ in range(3)])

    def forward(self, xs):
        zs = self.deq([f(x) for f, x in zip(self.front, xs)])
        return [x + b(z) for b, z, x in zip(self.back, zs, xs)]     # yaml latent_fusion.residual: true


class TripleLatent(nn.Module):
    def __init__(self, c, act, cfg):
        super().__init__()
        lat = c // 4
        self.pre = nn.ModuleList([nn.Sequential(act, nn.Conv1d(c, lat, 7, padding="same", bias=False, padding_mode=cfg.pad_mode), act)
                                  for _ in range(3)])
        self.latent = TripleAutoFusion(lat, lat // 4, lat, 3, cfg)
        self.post = nn.ModuleList([nn.Sequential(nn.Conv1d(lat, c, 7, padding="same", bias=False, padding_mode=cfg.pad_mode), act)
                                   for _ in range(3)])

    def forward(self, xs):
        return [p(x) for p, x in zip(self.post, self.latent([q(x) for q, x in zip(self.pre, xs)]))]


class LastBlock(nn.Module):
    def __init__(self, cin, m, cfg):
        super().__init__()
        self.mscam = nn.ModuleList([nn.Sequential(nn.Conv1d(cin, m, 1, padding="same", bias=False, padding_mode=cfg.pad_mode),
                                                  MSCAM(m, m // 2, cfg)) for _ in range(3)])
        self.ac_res, self.ac_bridge = nn.Conv1d(PA, m, 1), nn.Conv1d(m, m, 1, bias=False)     # pconv + pointwise
        self.bc_res = nn.Conv1d(PB, m, 1)                                                     # skip + pointwise
        self.last = nn.Conv1d(3 * m, m, 1, padding="same", bias=False, padding_mode=cfg.pad_mode)

    def forward(self, xs, res):
        ac, bc, fu = [f(x) for f, x in zip(self.mscam, xs)]
        ac = ac * self.ac_bridge(self.ac_res(res[0]))
        bc = bc * self.bc_res(res[1])
        return self.last(torch.cat([ac, bc, fu], dim=1))


class DBMIF(nn.Module):
    def __init__(self, cfg, channels=(16, 32, 64, 128)):
        super().__init__()
        act = nn.LeakyReLU(0.01)
        self.act = act
        self.pqmf = PQMF()
        self.first_att = DIAF(M, cfg)            # first_conv_ac/bc are Identity since pa == pb == m
        self.first_fusion = TripleGateFusion(M, channels[0], 3, cfg)
        pairs = list(zip(channels[:-1], channels[1:], STRIDES))
        self.enc = nn.ModuleList([nn.ModuleList([EncBlock(ci, co, s, act, cfg) for _ in range(3)]) for ci, co, s in pairs])
        self.enc_fusion = nn.ModuleList([TripleGateFusion(c, c, 3, cfg) for c in channels[1:]])
        self.latent = TripleLatent(channels[-1], act, cfg)
        rev = list(zip(channels[::-1][:-1], channels[::-1][1:], STRIDES[::-1]))
        self.bridge = nn.ModuleList([nn.ModuleList([GateAttBridge(ci) for _ in range(3)]) for ci, _, _ in rev])
        self.dec = nn.ModuleList([nn.ModuleList([DecBlock(2 * ci, co, s, act, cfg) for _ in range(3)]) for ci, co, s in rev])
        self.dec_fusion = nn.ModuleList([TripleGateFusion(co, co, 1, cfg) for _, co, _ in rev])
        self.last = LastBlock(channels[0], M, cfg)

    def forward(self, x):                        # x: (B, 2, L), channel 0 = air-conduction, 1 = bone-conduction
        ac = self.pqmf.analysis(x[:, 0:1], PA)
        bc = self.pqmf.analysis(x[:, 1:2], PB)
        first = [ac, bc, self.first_att(ac, bc)]
        h = self.first_fusion(first)
        skips = []
        for blocks, fusion in zip(self.enc, self.enc_fusion):
            h = [b(v) for b, v in zip(blocks, h)]
            skips.append(h)
            h = fusion(h)
        h = self.latent(h)
        for bridges, decs, fusion in zip(self.bridge, self.dec, self.dec_fusion):
            enc = skips.pop()
            h = [d(br(e, v)) for br, d, e, v in zip(bridges, decs, enc, h)]
            h = fusion(h)
        dec = torch.tanh(self.last(h, first))
        return torch.sum(self.pqmf.synthesis(dec), 1, keepdim=True)


def _input(n=6):
    return lambda: torch.randn(1, 2, MULTIPLE * n - PQMF_K)


@register("dbmif_stream", _input(), tags={"speech", "dbmif", "no_export"}, length_step=MULTIPLE)
def dbmif_stream():
    return DBMIF(Cfg())


@register("dbmif_stream_cumulative", _input(), tags={"speech", "dbmif", "no_export"}, length_step=MULTIPLE)
def dbmif_stream_cumulative():
    """Closer to the original: the global average pool becomes a running mean, GroupNorm(1, C) a cumulative LayerNorm."""
    return DBMIF(Cfg(gap="cummean", norm="cln"))


@register("dbmif_stream_ema", _input(), tags={"speech", "dbmif", "no_export"}, length_step=MULTIPLE)
def dbmif_stream_ema():
    """The global average pool becomes an exponential moving average (linear_scan), GroupNorm(1, C) a cumulative LayerNorm."""
    return DBMIF(Cfg(gap="ema", norm="cln"))


@register("dbmif_orig_reflect_pad", _input(), tags={"dbmif", "unsupported", "no_export"}, expect_error=UnsupportedOpError, length_step=MULTIPLE)
def dbmif_orig_reflect_pad():
    return DBMIF(Cfg(pad_mode="reflect"))


@register("dbmif_orig_global_avg_pool", _input(), tags={"dbmif", "unsupported", "no_export"}, expect_error=UnsupportedOpError, length_step=MULTIPLE)
def dbmif_orig_global_avg_pool():
    return DBMIF(Cfg(gap="adaptive"))


@register("dbmif_orig_groupnorm", _input(), tags={"dbmif", "unsupported", "no_export"}, expect_error=UnsupportedOpError, length_step=MULTIPLE)
def dbmif_orig_groupnorm():
    return DBMIF(Cfg(norm="group"))
