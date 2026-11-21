"""Fused SDPA over time with a banded attn_mask: rewritten to window_attention (sdpa_rewrite.py) and streamed exactly.

The zoo entries `sdpa_sliding_window`, `sdpa_alibi_causal` and `bad_sdpa_block_mask` run through every layer;
these tests pin the band detection, its refusals, and window_attention's `bias` / `scale`.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, export_for_streaming, streamize, window_attention
from streamization.sdpa_rewrite import REJECTED, banded_sdpa_as_window


def _offsets(T):
    i = torch.arange(T)
    return i[None, :] - i[:, None]                                   # j - i


class Masked(nn.Module):
    """Single-head self-attention over (B, T, D) with attn_mask = mask_of(T, x) (time on L and S)."""

    def __init__(self, mask_of, **kw):
        super().__init__()
        self.mask_of, self.kw = mask_of, kw

    def forward(self, x):
        q = x.unsqueeze(1)
        return F.scaled_dot_product_attention(q, torch.tanh(q), q * 0.5, attn_mask=self.mask_of(x), **self.kw).squeeze(1)


def band(past, future):
    def mask_of(x):
        d = _offsets(x.shape[1])
        return (d >= -past) & (d <= future)
    return mask_of


# --- window_attention's bias and scale ---------------------------------------------------------------------------------

@pytest.mark.parametrize("past,future", [(0, 0), (3, 0), (2, 2)])
def test_window_attention_bias_and_scale_equal_masked_sdpa(past, future):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 9, 4, dtype=torch.float64) for _ in range(3))
    bias = torch.randn(3, past + future + 1, dtype=torch.float64)    # one bias per head and offset
    d = _offsets(9)
    full = bias[:, (d + past).clamp(0, past + future)].masked_fill((d < -past) | (d > future), float("-inf"))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=full, scale=0.3)
    torch.testing.assert_close(window_attention(q, k, v, past, future, bias=bias, scale=0.3), ref)


# --- rewritten and streamed ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("past,future", [(0, 0), (4, 0), (0, 3), (5, 2)])
def test_a_banded_bool_mask_streams_exactly(past, future):
    assert_streams_equal(Masked(band(past, future)), torch.randn(2, 30, 4, dtype=torch.float64), time_dim=1)


def test_a_mask_expanded_over_batch_and_heads_streams_exactly():
    """(B, 1, T, T) built with expand: the bias keeps one slice, so a different batch size still broadcasts."""
    def mask_of(x):
        return band(3, 1)(x).expand(x.shape[0], 1, x.shape[1], x.shape[1])
    assert_streams_equal(Masked(mask_of), torch.randn(2, 30, 4, dtype=torch.float64), time_dim=1)


def test_an_exported_graph_is_rewritten_and_streams_exactly():
    m, x = Masked(band(3, 2)), torch.randn(2, 30, 4)
    gm = export_for_streaming(m, x, time_dim=1)
    assert_streams_equal(m, x, time_dim=1, gm=gm, dtype=torch.float32)


def test_a_slice_of_a_max_length_buffer_streams_through_export():
    """GPT-style `self.band[:T, :T]`: fx cannot trace the slice by a proxy, torch.export can."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            d = _offsets(256)
            self.register_buffer("band", (d <= 0) & (d >= -5))

        def forward(self, x):
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, attn_mask=self.band[:x.shape[1], :x.shape[1]]).squeeze(1)
    m, x = M(), torch.randn(2, 30, 4)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


@pytest.mark.parametrize("export", [False, True])
def test_a_mask_built_in_place_is_rewritten(export):
    """`masked_fill_` survives dead-code elimination; the rewrite erases it with the rest of the mask sub-graph."""
    def mask_of(x):
        d = _offsets(x.shape[1])
        return torch.zeros_like(d, dtype=x.dtype).masked_fill_((d < -3) | (d > 1), float("-inf"))
    m, x = Masked(mask_of), torch.randn(2, 30, 4, dtype=torch.float64)
    gm = export_for_streaming(m, x, time_dim=1) if export else None
    assert_streams_equal(m, x, time_dim=1, gm=gm)


def test_an_in_place_write_read_elsewhere_is_kept():
    """`masked_fill_` builds the mask and `buf` is also read after it: the rewrite must keep that write."""
    class M(nn.Module):
        def forward(self, x):
            d = _offsets(x.shape[1])
            buf = torch.zeros_like(d, dtype=x.dtype)
            mask = buf.masked_fill_((d < -2) | (d > 0), float("-inf"))
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, attn_mask=mask).squeeze(1) + buf.clamp(min=0).sum()
    gm = banded_sdpa_as_window(torch.fx.symbolic_trace(M()), torch.randn(2, 20, 4), 1)
    assert not any(n.target is F.scaled_dot_product_attention for n in gm.graph.nodes)
    assert any(n.target == "masked_fill_" for n in gm.graph.nodes)


@pytest.mark.parametrize("through_view", [False, True])
def test_a_mask_written_in_place_outside_its_computation_is_not_rewritten(through_view):
    """A statement `buf.logical_and_(...)` narrows a band after it was built. It is not an ancestor of the mask,
    so evaluating the mask alone would see the wider band: the rewrite must not trust it."""
    class M(nn.Module):
        def forward(self, x):
            d = _offsets(x.shape[1])
            buf = (d >= -4) & (d <= 0)
            target = buf.view(-1) if through_view else buf
            target.logical_and_(((d >= -2) & (d <= 0)).view(-1) if through_view else (d >= -2))
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, attn_mask=buf).squeeze(1)
    x = torch.randn(2, 20, 4)
    gm = banded_sdpa_as_window(torch.fx.symbolic_trace(M()), x, 1)
    sdpa = [n for n in gm.graph.nodes if n.target is F.scaled_dot_product_attention]
    assert len(sdpa) == 1 and "in place" in sdpa[0].meta[REJECTED]


def test_the_callers_graph_is_left_untouched():
    m, x = Masked(band(2, 0)), torch.randn(2, 20, 4)
    gm = export_for_streaming(m, x, time_dim=1)
    before = [n.format_node() for n in gm.graph.nodes]
    streamize(gm, x, time_dim=1)
    assert [n.format_node() for n in gm.graph.nodes] == before
    assert not [b for b in dict(gm.named_buffers()) if "band_bias" in b]


def test_a_mask_without_time_is_not_the_rewrites_business():
    """Attention within a frame with a constant (F, F) mask: left to the handler, which streams it pointwise."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("m", torch.tril(torch.ones(6, 6, dtype=torch.bool)))

        def forward(self, x):                                        # (B, T, F, D): time on a batch dim
            return F.scaled_dot_product_attention(x, x, x, attn_mask=self.m)
    assert_streams_equal(M(), torch.randn(2, 20, 6, 4, dtype=torch.float64), time_dim=1)


# --- refused, naming the SDPA node and why ---------------------------------------------------------------------------

def _refusal(mask_of, **kw):
    with pytest.raises(UnsupportedOpError) as e:
        streamize(Masked(mask_of, **kw), torch.randn(2, 24, 4), time_dim=1)
    return e.value


def test_plain_causal_is_refused_as_unbounded():
    e = _refusal(lambda x: _offsets(x.shape[1]) <= 0)
    assert "scaled_dot_product_attention" in e.node and "not a bounded band" in str(e)


def test_a_block_mask_is_refused_as_not_a_band():
    def block(x):
        i = torch.arange(x.shape[1]) // 4
        return i[None, :] <= i[:, None]
    assert "not a band" in str(_refusal(block))


def test_a_band_without_the_frame_itself_is_refused():
    """Offsets -3 .. -1: frame 0 has no key, a fully masked row (NaN in SDPA)."""
    assert "attend to itself" in str(_refusal(band(3, -1)))


def test_a_band_whose_width_follows_the_length_is_refused():
    def growing(x):
        T = x.shape[1]
        d = _offsets(T)
        return (d <= 0) & (d >= -(T // 8))
    assert "same band" in str(_refusal(growing))


def test_a_mask_reading_the_input_values_is_not_rewritten():
    """`y` reaches the mask both through `y.shape` and through its values; the second must not be missed."""
    class M(nn.Module):
        def forward(self, x):
            y = x * 2
            d = _offsets(y.shape[1])
            mask = ((d >= -2) & (d <= 0)).to(x.dtype).log() + y[0, :1, :1]
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, attn_mask=mask).squeeze(1)
    x = torch.randn(2, 20, 4)
    gm = banded_sdpa_as_window(torch.fx.symbolic_trace(M()), x, 1)
    sdpa = [n for n in gm.graph.nodes if n.target is F.scaled_dot_product_attention]
    assert len(sdpa) == 1 and "values" in sdpa[0].meta[REJECTED]
    with pytest.raises(UnsupportedOpError):
        streamize(M(), x, time_dim=1)


def test_dropout_with_a_mask_is_not_rewritten():
    gm = banded_sdpa_as_window(torch.fx.symbolic_trace(Masked(band(2, 0), dropout_p=0.1)), torch.randn(2, 20, 4), 1)
    sdpa = [n for n in gm.graph.nodes if n.target is F.scaled_dot_product_attention]
    assert len(sdpa) == 1 and "dropout_p" in sdpa[0].meta[REJECTED]
