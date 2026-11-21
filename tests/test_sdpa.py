"""Fused scaled_dot_product_attention: streamed exactly when no frame attends to another frame, refused otherwise.

Two layouts are pointwise in time: time on a batch dim of q, k, v (attention within a frame, e.g. over frequency
bins) and time on q's L dim with key / value free of time (each frame queries a fixed memory). The zoo entries
`sdpa_over_frequency` / `sdpa_query_memory` run them through every layer; these tests pin the handler's edges.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import AxisTrackingError, UnsupportedOpError, export_for_streaming, streamize


class OverBins(nn.Module):
    """(B, T, F, D) -> attention over F within each frame; `**kw` goes to the SDPA call."""

    def __init__(self, **kw):
        super().__init__()
        self.kw = kw

    def forward(self, x):
        q = x.unsqueeze(2)                                         # (B, T, 1 head, F, D)
        return F.scaled_dot_product_attention(q, torch.tanh(q), q * 0.5, **self.kw).squeeze(2)


class QueryMemory(nn.Module):
    """(B, T, D): each frame queries a fixed 5-slot memory; `mask` is (B, T, 5) or None."""

    def __init__(self, with_mask=False, **kw):
        super().__init__()
        self.mem = nn.Parameter(torch.randn(1, 5, 4))
        self.with_mask, self.kw = with_mask, kw

    def forward(self, x):
        mask = torch.sigmoid(x[..., :1]) * torch.ones(5) if self.with_mask else None   # (B, T, 5), time on L
        return F.scaled_dot_product_attention(x, self.mem, self.mem, attn_mask=mask, **self.kw)


@pytest.mark.parametrize("kw", [{}, {"is_causal": True}, {"scale": 0.3}])
def test_attention_within_a_frame_streams_exactly(kw):
    """is_causal over F (not time) is just an intra-frame mask: still pointwise in time."""
    assert_streams_equal(OverBins(**kw), torch.randn(2, 24, 6, 4, dtype=torch.float64), time_dim=1)


@pytest.mark.parametrize("with_mask", [False, True])
def test_a_frame_querying_a_fixed_memory_streams_exactly(with_mask):
    torch.manual_seed(0)
    assert_streams_equal(QueryMemory(with_mask).double(), torch.randn(2, 20, 4, dtype=torch.float64), time_dim=1)


def test_q_k_v_with_different_lookaheads_are_synchronised():
    """k comes through a conv with one frame of lookahead, q / v do not: a SYNC delays them to meet k."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 3, (3, 1), padding=(1, 0))    # time on dim 2 of (B, C, T, F)

        def forward(self, x):                                      # (B, 3, T, F)
            k = self.conv(x)
            to_q = lambda t: t.permute(0, 2, 3, 1).unsqueeze(2)     # (B, T, 1, F, 3)
            return F.scaled_dot_product_attention(to_q(x), to_q(k), to_q(torch.relu(x))).squeeze(2)
    torch.manual_seed(0)
    assert_streams_equal(M().double(), torch.randn(2, 3, 22, 5, dtype=torch.float64), time_dim=2)


def test_the_exported_op_streams_exactly():
    torch.manual_seed(0)
    m, x = OverBins(), torch.randn(2, 24, 6, 4)
    gm = export_for_streaming(m, x, time_dim=1)
    assert any("scaled_dot_product_attention" in str(n.target) for n in gm.graph.nodes)
    assert_streams_equal(m, x, time_dim=1, gm=gm, dtype=torch.float32)


def _refused(model, x, time_dim, exc=UnsupportedOpError):
    with pytest.raises(exc) as e:
        streamize(model, x, time_dim=time_dim)
    assert e.value.node
    return str(e.value)


@pytest.mark.parametrize("role", ["key", "value"])
def test_time_on_the_key_axis_is_refused(role):
    """A frame attending to other frames' keys or values: attention over time."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Parameter(torch.randn(1, 3, 4))

        def forward(self, x):                                      # (B, T, 4): time on S
            kv = {"key": x, "value": x}
            kv["key" if role == "value" else "value"] = torch.ones(1, 1, 4) * x
            return F.scaled_dot_product_attention(self.q, kv["key"], kv["value"])
    assert "attention over the time axis" in _refused(M(), torch.randn(2, 20, 4), 1)


def test_is_causal_with_time_on_the_query_axis_is_refused():
    """The causal mask is anchored at frame 0: frame i sees memory slots 0..i, not shift-invariant."""
    assert "is_causal" in _refused(QueryMemory(is_causal=True), torch.randn(2, 20, 4), 1)


def test_dropout_is_refused():
    """SDPA applies dropout_p even in eval mode: the stream would not be deterministic."""
    assert "dropout_p" in _refused(OverBins(dropout_p=0.1), torch.randn(2, 20, 6, 4), 1)


def test_gqa_with_time_on_a_batch_dim_streams_exactly():
    """4 query heads share 2 key / value heads; time is the dim before the heads."""
    class M(nn.Module):
        def forward(self, x):                                      # (B, T, 4 heads, F, D)
            return F.scaled_dot_product_attention(x, x[:, :, :2] * 0.5, torch.tanh(x[:, :, :2]), enable_gqa=True)
    assert_streams_equal(M(), torch.randn(2, 18, 4, 5, 3, dtype=torch.float64), time_dim=1)


def test_gqa_with_time_on_the_heads_dim_is_refused():
    """A fixed 2 key heads against T query heads: query head h would use key head h // (T / 2)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.kv = nn.Parameter(torch.randn(1, 2, 6, 4))

        def forward(self, x):                                      # (B, T, F, D): time on the heads dim
            return F.scaled_dot_product_attention(x, self.kv, self.kv, enable_gqa=True)
    assert "varies along it" in _refused(M(), torch.randn(2, 20, 6, 4), 1)


def test_a_mask_without_time_but_the_full_length_is_refused():
    """A (T, 5) constant mask is baked at one length: it has no time axis but varies along it."""
    class M(QueryMemory):
        def forward(self, x):
            return F.scaled_dot_product_attention(x, self.mem, self.mem, attn_mask=self.m)
    m = M()
    m.register_buffer("m", torch.zeros(20, 5))
    assert "sequence length changes" in _refused(m, torch.randn(2, 20, 4), 1, AxisTrackingError)


def test_exported_multihead_attention_is_refused_at_the_fused_op():
    """nn.MultiheadAttention exports to linear + SDPA with time on L and S: refused at the SDPA node."""
    mha = nn.MultiheadAttention(8, 2, batch_first=True).eval()

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.mha = mha

        def forward(self, x):
            return self.mha(x, x, x, need_weights=False)[0]
    gm = export_for_streaming(M(), torch.randn(2, 20, 8), time_dim=1)
    msg = _refused(gm, torch.randn(2, 20, 8), 1)
    assert "attention over the time axis" in msg and "scaled_dot_product_attention" in msg
