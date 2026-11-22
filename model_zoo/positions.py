"""Absolute positional encodings and rotary embeddings: the frame index from `arange(T)` or a table sliced to T.

`streamization/positions.py` rewrites both into an int64 frame counter (a cumsum of ones, Kind.SCAN), so they stream
exactly; whatever reads the index afterwards (sin / cos, an outer product, an Embedding, a lookup) is pointwise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import AxisTrackingError, StreamizationError, UnsupportedOpError, window_attention

from . import randn, register

_D = 8
_MAX_LEN = 512


def _inv_freq(d: int) -> torch.Tensor:
    return 1.0 / (10000 ** (torch.arange(0, d, 2, dtype=torch.float32) / d))


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


class _Rotary(nn.Module):
    """The rotary embedding of the common reference code: angles t * inv_freq for t = arange(T), duplicated."""

    def __init__(self, d: int):
        super().__init__()
        self.register_buffer("inv_freq", _inv_freq(d))

    def forward(self, x, seq_dim: int):
        t = torch.arange(x.shape[seq_dim], device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _apply_rotary(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


@register("pos_sinusoidal_arange", randn(2, 40, _D), time_dim=1, tags={"position"})
def pos_sinusoidal_arange():
    """Vaswani's sinusoidal encoding computed on the fly from arange(T), then a Linear."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", _inv_freq(_D))
            self.fc = nn.Linear(_D, _D)

        def forward(self, x):                                   # (B, T, D)
            pos = torch.arange(x.size(1), dtype=x.dtype)[:, None] * self.inv_freq.to(x.dtype)
            return self.fc(x + torch.cat([pos.sin(), pos.cos()], dim=-1))
    return M()


@register("pos_learned_table_after_conv", randn(2, 4, 40), tags={"position"})
def pos_learned_table_after_conv():
    """A learned table sliced to the length (`pe[:, :T]`), added after a centred conv: the positions are those of
    the conv's output frames, which lag the input by the conv's lookahead."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, _D, 3, padding=1)
            self.pe = nn.Parameter(torch.randn(1, _MAX_LEN, _D))

        def forward(self, x):                                   # (B, C, T)
            y = self.conv(x).transpose(1, 2)                    # (B, T, D)
            return y + self.pe[:, : y.size(1)]
    return M()


@register("pos_embedding_arange", randn(2, 40, _D), time_dim=1, tags={"position"})
def pos_embedding_arange():
    """nn.Embedding over the positions: Embedding(arange(T))."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Embedding(_MAX_LEN, _D)

        def forward(self, x):
            return x + self.pos(torch.arange(x.size(1), device=x.device))
    return M()


@register("pos_after_strided_conv", randn(2, 4, 48), tags={"position"})
def pos_after_strided_conv():
    """Positions of a subsampled sequence: arange over the length after a stride-2 conv, so the counter runs at
    half the input rate."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, _D, 4, stride=2)
            self.register_buffer("inv_freq", _inv_freq(2 * _D))

        def forward(self, x):
            y = self.conv(x)                                    # (B, D, T')
            pos = torch.arange(y.shape[-1], dtype=y.dtype)[:, None] * self.inv_freq.to(y.dtype)
            return y + pos.sin().t()
    return M()


@register("rope_reference", randn(2, 40, _D), time_dim=1, tags={"position"})
def rope_reference():
    """The rotary embedding as reference implementations write it (outer product, duplicated angles, rotate_half by
    slicing) on a projection of the input."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(_D, _D)
            self.rope = _Rotary(_D)

        def forward(self, x):
            q = self.proj(x)
            cos, sin = self.rope(q, seq_dim=1)
            return _apply_rotary(q, cos, sin)
    return M()


@register("rope_window_attention", randn(2, 40, _D), time_dim=1, tags={"position", "attention"})
def rope_window_attention():
    """RoPE on q and k, then bounded attention: 4 frames back, 1 ahead. The keys are cached already rotated."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(_D, 3 * _D)
            self.rope = _Rotary(_D)

        def forward(self, x):
            h = self.qkv(x)
            q, k, v = h[..., :_D], h[..., _D:2 * _D], h[..., 2 * _D:]
            cos, sin = self.rope(q, seq_dim=1)
            return window_attention(_apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin), v, 4, 1)
    return M()


@register("rope_banded_sdpa", randn(2, 36, _D), time_dim=1, tags={"position", "attention"})
def rope_banded_sdpa():
    """A causal sliding-window transformer layer with RoPE, as streaming audio codecs build it: two heads, a mask
    of 6 past frames built from the same arange as the rotary angles, the fused SDPA."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(_D, 3 * _D)
            self.out = nn.Linear(_D, _D)
            self.register_buffer("inv_freq", _inv_freq(_D // 2))

        def forward(self, x):                                   # (B, T, D)
            B, T = x.shape[0], x.shape[1]
            h = self.qkv(x).view(B, T, 3, 2, _D // 2).permute(2, 0, 3, 1, 4)    # (3, B, H, T, Dh)
            q, k, v = h[0], h[1], h[2]
            t = torch.arange(T, device=x.device)
            ang = t[:, None].to(x.dtype) * self.inv_freq.to(x.dtype)
            ang = torch.cat([ang, ang], dim=-1)
            q, k = _apply_rotary(q, ang.cos(), ang.sin()), _apply_rotary(k, ang.cos(), ang.sin())
            d = t[None, :] - t[:, None]
            mask = torch.zeros_like(d, dtype=x.dtype).masked_fill(~((d <= 0) & (d >= -6)), float("-inf"))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)       # (B, H, T, Dh)
            return self.out(o.transpose(1, 2).reshape(B, T, _D))
    return M()


# ---- rejected -------------------------------------------------------------------------------------------------


@register("bad_positional_arange_offset", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_positional_arange_offset():
    """arange(1, T + 1): only arange(0, T, 1) is the frame index."""
    class M(nn.Module):
        def forward(self, x):
            return x + torch.arange(1, x.size(-1) + 1)
    return M()


@register("bad_positional_table_offset", randn(1, 20, _D), time_dim=1, expect_error=StreamizationError,
          tags={"unsupported"})
def bad_positional_table_offset():
    """A table sliced from an offset, pe[1:T + 1]: not the frame index either. (fx refuses the slice as a constant
    that varies with the length, AxisTrackingError; export as a slice bound by the length, UnsupportedOpError.)"""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.randn(_MAX_LEN, _D))

        def forward(self, x):
            return x + self.pe[1: x.size(1) + 1]
    return M()


@register("bad_relative_positions", randn(1, 20, _D), time_dim=1, expect_error=AxisTrackingError,
          tags={"unsupported"})
def bad_relative_positions():
    """All pairwise offsets j - i outside an attention mask: a (T, T) matrix, time on two dims."""
    class M(nn.Module):
        def forward(self, x):
            i = torch.arange(x.size(1))
            rel = (i[None, :] - i[:, None]).to(x.dtype)
            return x + rel.sum(-1, keepdim=True)
    return M()
