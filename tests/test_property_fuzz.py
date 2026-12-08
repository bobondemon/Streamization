"""Property: a generated model streams exactly, under a generated chunking.

`test_fuzz.py` draws 24 seeded Conv1d-ish chains with batch 1, 3 channels and length 120. Here the
model, its shapes and the chunking are all generated, and a failure shrinks to the smallest model
that breaks. What varies:

  * layout: (B, C, T), (B, T, C) (time in the middle, via a transposing wrapper) and (B, C, T, F)
    with 2D convs / pools over the time axis (time_dim=2);
  * batch 1..3, channels 1..4, length 30..150 (rarely a multiple of the cumulative stride);
  * layers: conv (stride / padding / dilation), max / avg pool, same-length residual branch,
    causal conv, crop, activation, transposed conv, upsample, GRU, a cross-band block (time folded into
    the batch, a conv and an einsum along the channels of every frame), multi-scale retention, a Mamba block, a conv cut back to the input length
    (`[..., :x.shape[-1]]`), a GLU written with chunk;
  * one or two outputs (the second tapped from the middle of the net, at another rate).
"""
import hypothesis.strategies as st
import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, assume, given, settings

from helpers import prepare_stream, tolerances
from streamization import Mamba, MultiScaleRetention, WindowAttention
from streamization.runner import verify_equivalence
from strategies import assume_not_degenerate, chunk_sizes, examples
from test_fuzz import Branch, Causal, Crop, GRUWrap


class Branch2d(nn.Module):
    """x + f(x), f keeping the shape: odd time kernel, symmetric padding."""

    def __init__(self, c, kt, dt):
        super().__init__()
        self.f = nn.Conv2d(c, c, (kt, 3), padding=((kt - 1) * dt // 2, 1), dilation=(dt, 1))

    def forward(self, x):
        return x + torch.relu(self.f(x))


class Crop2d(nn.Module):
    def __init__(self, head, tail):
        super().__init__()
        self.head, self.tail = head, tail

    def forward(self, x):
        if self.head:
            x = x[:, :, self.head:]
        if self.tail:
            x = x[:, :, : -self.tail]
        return x


class TimeMiddle(nn.Module):
    """(B, T, C) in and out around a (B, C, T) body, so the time axis is not the last one."""

    def __init__(self, body, two_out):
        super().__init__()
        self.body, self.two_out = body, two_out        # decided here: a tracer cannot ask a Proxy whether it is a tensor

    def forward(self, x):
        y = self.body(x.transpose(1, 2))
        return tuple(t.transpose(1, 2) for t in y) if self.two_out else y.transpose(1, 2)


class TwoOut(nn.Module):
    """(tap, final): the second output is the first one run through the rest of the net."""

    def __init__(self, head, tail):
        super().__init__()
        self.head, self.tail = head, tail

    def forward(self, x):
        h = self.head(x)
        return h, self.tail(h)


_ACTS = ["relu", "tanh", "gelu", "bn", "prelu"]


class CrossBand(nn.Module):
    """(B, C, T): every frame on its own, time folded into the batch: a conv and an einsum along the channels."""

    def __init__(self, c, k):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding="same")
        self.w = nn.Parameter(torch.randn(c, c) / c ** 0.5)

    def forward(self, x):
        B, C, T = x.shape
        y = self.conv(x.transpose(1, 2).reshape(B * T, 1, C))
        y = torch.einsum("...c,dc->...d", y, self.w)
        return x + y.reshape(B, T, C).transpose(1, 2)


class RetWrap(nn.Module):
    """(B, C, T) -> multi-scale retention over time -> (B, C, T): one head, so any channel count works."""

    def __init__(self, c, decay):
        super().__init__()
        self.r = MultiScaleRetention(c, 1, [decay], value_factor=1)

    def forward(self, x):
        return self.r(x.transpose(1, 2)).transpose(1, 2)


class PadCut(nn.Module):
    """mamba_ssm's short conv: padded on both sides, then cut back to the input length with a length read off the input."""

    def __init__(self, c, k, p):
        super().__init__()
        self.conv = nn.Conv1d(c, c, k, padding=p)

    def forward(self, x):
        return self.conv(x)[..., : x.shape[-1]]


class Glu(nn.Module):
    """A gated linear unit written with chunk along the channels: a tuple of two pieces, both frame-wise."""

    def __init__(self, c):
        super().__init__()
        self.proj = nn.Conv1d(c, 2 * c, 1)

    def forward(self, x):
        a, b = self.proj(x).chunk(2, dim=1)
        return a * torch.sigmoid(b)


class MambaWrap(nn.Module):
    """(B, C, T) -> a Mamba block over time (selective scan, a decay per frame) -> (B, C, T)."""

    def __init__(self, c, d_state, d_conv):
        super().__init__()
        self.m = Mamba(c, d_state=d_state, d_conv=d_conv, expand=1)

    def forward(self, x):
        return self.m(x.transpose(1, 2)).transpose(1, 2)


class AttnWrap(nn.Module):
    """(B, C, T) -> windowed self-attention over time -> (B, C, T): one head, so any channel count works."""

    def __init__(self, c, past, future):
        super().__init__()
        self.a = WindowAttention(c, 1, past, future)

    def forward(self, x):
        return self.a(x.transpose(1, 2)).transpose(1, 2)


@st.composite
def layer_specs(draw, family):
    """A list of layer tuples; `s` tracks the cumulative stride so convt / upsample only follow a downsample."""
    specs, s = [], 1
    for _ in range(draw(st.integers(1, 6))):
        kinds = ["conv", "conv", "pool", "branch", "act", "crop"]
        if family == "1d":
            kinds += ["causal", "gru", "attn", "crossband", "ret", "mamba", "padcut", "glu"]
        if s >= 2 and family == "1d":
            kinds += ["convt", "up"]
        kind = draw(st.sampled_from(kinds))
        if kind == "conv":
            k, st_, p = draw(st.integers(1, 6)), draw(st.sampled_from([1, 1, 2, 3])) if s <= 8 else 1, None
            specs.append(("conv", k, st_, draw(st.integers(0, k)), draw(st.sampled_from([1, 1, 2]))))
            s *= st_
        elif kind == "pool":
            k = draw(st.integers(2, 4))
            st_ = draw(st.sampled_from([1, 2])) if s <= 8 else 1
            specs.append(("pool", draw(st.sampled_from(["max", "avg"])), k, st_, draw(st.integers(0, k // 2))))
            s *= st_
        elif kind == "branch":
            specs.append(("branch", draw(st.sampled_from([3, 5, 7])), draw(st.sampled_from([1, 2]))))
        elif kind == "causal":
            specs.append(("causal", draw(st.integers(2, 4)), draw(st.sampled_from([1, 2, 4]))))
        elif kind == "crop":
            specs.append(("crop", draw(st.integers(0, 3)), draw(st.integers(0, 3))))
        elif kind == "act":
            specs.append(("act", draw(st.sampled_from(_ACTS))))
        elif kind == "convt":
            st_ = draw(st.sampled_from([2, 3]))
            k = draw(st.integers(1, 2 * st_ + 1))
            specs.append(("convt", st_, k, draw(st.integers(0, k)), draw(st.integers(0, st_ - 1))))
            s /= st_
        elif kind == "up":
            specs.append(("up",))
            s /= 2
        elif kind == "gru":
            specs.append(("gru",))
        elif kind == "attn":
            specs.append(("attn", draw(st.integers(0, 6)), draw(st.integers(0, 4))))
        elif kind == "crossband":
            specs.append(("crossband", draw(st.integers(1, 4))))
        elif kind == "ret":
            specs.append(("ret", draw(st.sampled_from([0.5, 0.9, 0.99, 1.0]))))
        elif kind == "mamba":
            specs.append(("mamba", draw(st.integers(1, 3)), draw(st.integers(1, 4))))
        elif kind == "padcut":
            k = draw(st.integers(1, 5))
            specs.append(("padcut", k, draw(st.integers(k // 2, k + 1))))     # 2p >= k - 1: never shorter than the input
        elif kind == "glu":
            specs.append(("glu",))
    return specs


def _build_layer(spec, c, family):
    kind = spec[0]
    two_d = family == "2d"
    if kind == "conv":
        _, k, st_, p, d = spec
        if two_d:
            return nn.Conv2d(c, c, (k, 3), stride=(st_, 1), padding=(p, 1), dilation=(d, 1))
        return nn.Conv1d(c, c, k, stride=st_, padding=p, dilation=d)
    if kind == "pool":
        _, which, k, st_, p = spec
        if two_d:
            cls = nn.MaxPool2d if which == "max" else nn.AvgPool2d
            return cls((k, 1), stride=(st_, 1), padding=(p, 0))
        return (nn.MaxPool1d if which == "max" else nn.AvgPool1d)(k, stride=st_, padding=p)
    if kind == "branch":
        return Branch2d(c, spec[1], spec[2]) if two_d else Branch(c, spec[1], spec[2])
    if kind == "causal":
        return Causal(c, spec[1], spec[2])
    if kind == "crop":
        return (Crop2d if two_d else Crop)(spec[1], spec[2])
    if kind == "act":
        return {"relu": nn.ReLU(), "tanh": nn.Tanh(), "gelu": nn.GELU(),
                "bn": nn.BatchNorm2d(c) if two_d else nn.BatchNorm1d(c), "prelu": nn.PReLU()}[spec[1]]
    if kind == "convt":
        _, st_, k, p, op = spec
        return nn.ConvTranspose1d(c, c, k, stride=st_, padding=p, output_padding=op)
    if kind == "up":
        return nn.Upsample(scale_factor=2)
    if kind == "attn":
        return AttnWrap(c, spec[1], spec[2])
    if kind == "crossband":
        return CrossBand(c, spec[1])
    if kind == "ret":
        return RetWrap(c, spec[1])
    if kind == "mamba":
        return MambaWrap(c, spec[1], spec[2])
    if kind == "padcut":
        return PadCut(c, spec[1], spec[2])
    if kind == "glu":
        return Glu(c)
    return GRUWrap(c)


@st.composite
def models(draw):
    """(model, example input, time_dim, batch_dim, family description for the failure message)."""
    family = draw(st.sampled_from(["1d", "1d", "time_middle", "2d"]))
    base = "2d" if family == "2d" else "1d"
    c, b, length = draw(st.integers(1, 4)), draw(st.integers(1, 3)), draw(st.integers(30, 150))
    layers = draw(layer_specs(base))
    two_out = draw(st.booleans()) and len(layers) >= 2
    seed = draw(st.integers(0, 2 ** 16))
    torch.manual_seed(seed)
    mods = [_build_layer(sp, c, base) for sp in layers]
    if two_out:
        cut = draw(st.integers(1, len(mods) - 1))
        body = TwoOut(nn.Sequential(*mods[:cut]), nn.Sequential(*mods[cut:]))
    else:
        body = nn.Sequential(*mods)
    if family == "2d":
        x, time_dim = torch.randn(b, c, length, draw(st.integers(4, 8))), 2
    elif family == "time_middle":
        body, x, time_dim = TimeMiddle(body, two_out), torch.randn(b, length, c), 1
    else:
        x, time_dim = torch.randn(b, c, length), -1
    return body.eval(), x, time_dim, 0, f"{family} seed={seed} c={c} b={b} L={length} two_out={two_out} layers={layers}"


@settings(max_examples=examples(60), deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(models(), st.data())
def test_generated_model_streams_exactly(case, data):
    model, x, time_dim, batch_dim, desc = case
    try:
        with torch.no_grad():
            y = model(x)
    except RuntimeError:                  # shapes that do not fit (a kernel longer than the signal, ...)
        assume(False)
    outs = y if isinstance(y, tuple) else (y,)
    td = time_dim % x.dim()
    assume(all(o.shape[td] >= 2 for o in outs))
    assume_not_degenerate(outs)
    gm, res, xd = prepare_stream(model, x, time_dim, batch_dim)
    rtol, atol = tolerances(xd)
    L = xd.shape[td]
    verify_equivalence(gm, res, xd, hops=[1, res.min_hop, 2 * res.min_hop + 1], rtol=rtol, atol=atol)
    verify_equivalence(gm, res, xd, chunk_sizes=data.draw(chunk_sizes(L, res.min_hop), label="chunking"), rtol=rtol, atol=atol)
