"""Ops that run on every frame on its own: conv / pool / upsample with time on their batch dim, and einsum.

The cross-band path of a SpatialNet-style model folds time into the batch, (B, T, H, F) -> (B*T, H, F), and runs a
conv along frequency and a grouped linear (an einsum) across frequencies. Both are pointwise in time
(`helpers.batch_axis_spec`, `pointwise._einsum`). The narrow-band path runs a masked self-attention: it streams
when its mask is a bounded band, and NBSS's own call, `nn.MultiheadAttention(..., attn_mask=band, is_causal=True)`,
is plain causal attention, because MHA drops the mask when given the hint. The whole layer is the zoo entry
`online_spatialnet_msa`.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from helpers import classify, spec_of
from streamization import UnsupportedOpError, export_for_streaming, streamize
from streamization.temporal import Kind


class CrossBand(nn.Module):
    """(B, C, T, F) -> fold time into the batch -> `op` along F on every frame (which may resize F) -> unfold."""

    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        B, C, T, Fq = x.shape
        y = self.op(x.transpose(1, 2).reshape(B * T, C, Fq))
        return y.reshape(B, T, C, -1).transpose(1, 2)


class FnOp(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


_W = torch.randn(3, 3, 3)


@pytest.mark.parametrize("op", [
    nn.Conv1d(3, 3, 3, padding="same"),
    nn.Conv1d(3, 3, 3, padding=1, padding_mode="reflect"),   # reflect along frequency, not time
    nn.Conv1d(3, 3, 2, stride=2),
    nn.ConvTranspose1d(3, 3, 2, stride=2),
    nn.MaxPool1d(3, stride=1, padding=1),
    nn.AvgPool1d(2, ceil_mode=True),
    nn.Upsample(scale_factor=2, mode="linear"),
    FnOp(lambda x: F.conv1d(x, _W, padding=1)),
    FnOp(lambda x: F.max_pool1d(x, 2)),
    FnOp(lambda x: F.interpolate(x, size=9)),
], ids=["conv_same", "conv_reflect", "conv_stride", "convt", "maxpool", "avgpool_ceil", "upsample_linear",
        "F_conv1d", "F_max_pool1d", "F_interpolate_size"])
def test_op_along_frequency_on_folded_frames_streams_exactly(op):
    torch.manual_seed(0)
    m, x = CrossBand(op).eval(), torch.randn(2, 3, 20, 8)
    assert_streams_equal(m, x, time_dim=2)


def test_folded_conv_is_pointwise_with_time_on_the_batch_dim():
    m, x = CrossBand(nn.Conv1d(3, 3, 3, padding="same")).eval(), torch.randn(2, 3, 20, 8)
    gm, infos = classify(m, x, time_dim=2)
    spec = spec_of(infos, "op")
    assert (spec.kind, spec.time_dim, spec.out_time_dim, spec.extra.get("folded")) == (Kind.POINTWISE, 0, 0, True)


def test_folded_conv_streams_through_export():
    torch.manual_seed(0)
    m, x = CrossBand(nn.Conv1d(3, 3, 3, padding="same")).eval(), torch.randn(2, 3, 20, 8)
    assert_streams_equal(m, x, time_dim=2, gm=export_for_streaming(m, x, time_dim=2), dtype=torch.float32)


# --- einsum -------------------------------------------------------------------------------------------------------------

class Einsum(nn.Module):
    def __init__(self, eq, wshape, time_first=False):
        super().__init__()
        self.eq, self.w, self.time_first = eq, nn.Parameter(torch.randn(*wshape)), time_first

    def forward(self, x):
        return torch.einsum(self.eq, self.w, x) if self.time_first else torch.einsum(self.eq, x, self.w)


@pytest.mark.parametrize("eq,wshape,out_t", [
    ("btc,dc->btd", (5, 4), 1),          # time under a letter of its own
    ("...c,dc->...d", (5, 4), 1),        # time inside the ellipsis
    ("btc,dc", (5, 4), 2),               # implicit output: alphabetical, b d t
    ("bTc,c->Tb", (4,), 0),              # time moved to the front
])
def test_einsum_with_time_as_a_batch_dim_streams_exactly(eq, wshape, out_t):
    torch.manual_seed(0)
    m, x = Einsum(eq, wshape).eval(), torch.randn(2, 20, 4)
    _, infos = classify(m, x, time_dim=1)
    spec = spec_of(infos, "einsum")
    assert (spec.kind, spec.time_dim, spec.out_time_dim) == (Kind.POINTWISE, 1, out_t)
    assert_streams_equal(m, x, time_dim=1)


def test_einsum_with_time_on_the_second_operand_and_a_list_of_operands():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 2, 4))

        def forward(self, x):                                   # (B, T, 2, 4) grouped linear, operands as a list
            return torch.einsum("gkh,btgh->btgk", [self.w.transpose(0, 1), x])
    torch.manual_seed(0)
    assert_streams_equal(M().eval(), torch.randn(2, 20, 2, 4), time_dim=1)


def test_einsum_grouped_linear_on_folded_frames_streams_through_export():
    """The full-band module of SpatialNet: (B*T, G, F) x (G, F', F) -> (B*T, G, F'), time folded into the ellipsis."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(2, 6, 6))

        def forward(self, x):                                   # (B, T, G, F)
            B, T, G, Fq = x.shape
            y = torch.einsum("...gf,gkf->...gk", x.reshape(B * T, G, Fq), self.w)
            return y.reshape(B, T, G, -1)
    torch.manual_seed(0)
    m, x = M().eval(), torch.randn(2, 20, 2, 6)
    assert_streams_equal(m, x, time_dim=1)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


@pytest.mark.parametrize("fn,match", [
    (lambda x: torch.einsum("btc->bc", x), "contracts over the time axis"),
    (lambda x: torch.einsum("btc,bdc->btd", x, x), "more than one time-bearing operand"),
    (lambda x: torch.einsum("btc,bsc->bts", x, x), "more than one time-bearing operand"),
], ids=["sum_over_time", "two_time_operands", "attention_scores"])
def test_einsum_that_mixes_frames_is_refused(fn, match):
    with pytest.raises(UnsupportedOpError, match=match):
        streamize(FnOp(fn).eval(), torch.randn(2, 20, 4), time_dim=1)


def test_exported_einsum_that_contracts_time_is_refused():
    m, x = FnOp(lambda x: torch.einsum("btc->bc", x)).eval(), torch.randn(2, 20, 4)
    with pytest.raises(UnsupportedOpError, match="contracts over the time axis"):
        streamize(export_for_streaming(m, x, time_dim=1), x, time_dim=1)


# --- the narrow-band masked self-attention of oSpatialNet ---------------------------------------------------------------

class NarrowBandMSA(nn.Module):
    """x + MHA over time on (B*F, T, H), with NBSS's mask: frame i attends to frames i-W+1 .. i."""

    def __init__(self, W=5, is_causal=False):
        super().__init__()
        self.mha = nn.MultiheadAttention(8, 2, batch_first=True)
        self.W, self.is_causal = W, is_causal

    def forward(self, x):                                       # (B, F, T, H)
        B, Fq, T, H = x.shape
        i = torch.arange(T, device=x.device)
        rel = i[:, None] - i[None, :]
        mask = torch.where((rel >= 0) & (rel < self.W), 0.0, float("-inf"))
        y = x.reshape(B * Fq, T, H)
        y = self.mha(y, y, y, need_weights=False, attn_mask=mask, is_causal=self.is_causal)[0]
        return x + y.reshape(B, Fq, T, H)


def test_exported_mha_with_a_causal_band_streams_exactly():
    torch.manual_seed(0)
    m, x = NarrowBandMSA().eval(), torch.randn(2, 3, 30, 8)
    res, _ = assert_streams_equal(m, x, time_dim=2, gm=export_for_streaming(m, x, time_dim=2), dtype=torch.float32)
    assert res.min_hop == 1


def test_mha_drops_the_band_when_given_is_causal():
    """Why NBSS's MSA is refused as written: with is_causal=True (and no key-padding mask or weights),
    nn.MultiheadAttention discards attn_mask and runs full causal attention, whatever the band says."""
    torch.manual_seed(0)
    m, x = NarrowBandMSA(is_causal=True).eval(), torch.randn(1, 1, 30, 8)
    T = x.shape[2]
    full = torch.full((T, T), float("-inf")).triu(1)
    y = x.reshape(1, T, 8)
    expected = x + m.mha(y, y, y, need_weights=False, attn_mask=full)[0].reshape(x.shape)
    torch.testing.assert_close(m(x), expected)
    with pytest.raises(UnsupportedOpError, match="scaled_dot_product_attention.*not streamable"):
        streamize(export_for_streaming(m, x, time_dim=2), x, time_dim=2)
