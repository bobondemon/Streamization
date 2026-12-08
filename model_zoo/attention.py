"""Attention over a bounded window (`WindowAttention` / `window_attention`), retention (`MultiScaleRetention`), and the attention
forms that stay refused."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import MultiScaleRetention, UnsupportedOpError, WindowAttention, window_attention

from . import randn, register


@register("window_attention_causal", randn(2, 40, 8), time_dim=1, tags={"attention"})
def window_attention_causal():
    """Causal window of 6 frames, residual and LayerNorm over channels: no lookahead, a bounded KV state."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.att = WindowAttention(8, 2, past=6)
            self.norm = nn.LayerNorm(8)

        def forward(self, x):
            return self.norm(x + self.att(x))
    return M()


@register("window_attention_lookahead", randn(2, 40, 8), time_dim=1, tags={"attention"})
def window_attention_lookahead():
    """4 frames back and 3 ahead: the attention branch is 3 frames late, so the residual needs a SYNC state."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.att = WindowAttention(8, 4, past=4, future=3)

        def forward(self, x):
            return x + self.att(x)
    return M()


@register("window_attention_stack", randn(2, 48, 8), time_dim=1, tags={"attention"})
def window_attention_stack():
    """Two layers with different windows and a feed-forward block between them: the lookaheads add up (2 + 1)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a1 = WindowAttention(8, 2, past=5, future=2)
            self.ff = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
            self.a2 = WindowAttention(8, 1, past=3, future=1)

        def forward(self, x):
            x = x + self.a1(x)
            x = x + self.ff(x)
            return x + self.a2(x)
    return M()


@register("window_attention_after_conv", randn(2, 8, 40), tags={"attention"})
def window_attention_after_conv():
    """A conv front end (time last) feeding the attention (time second), then back: the time axis moves through a transpose."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(8, 8, 3, padding=1)
            self.att = WindowAttention(8, 2, past=4, future=2)

        def forward(self, x):
            y = self.conv(x).transpose(1, 2)
            return self.att(y).transpose(1, 2)
    return M()


@register("window_attention_function", randn(2, 2, 36, 4), time_dim=2, tags={"attention"})
def window_attention_function():
    """The functional form on (B, heads, T, D) tensors: q, k, v are different pointwise views of one input."""
    class M(nn.Module):
        def forward(self, x):
            return window_attention(x, torch.tanh(x), x * 0.5, past=3, future=2)
    return M()


@register("bad_causal_sdpa", randn(1, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_causal_sdpa():
    """Plain causal attention is exact, but its KV cache grows with the sequence: refused, not approximated."""
    class M(nn.Module):
        def forward(self, x):
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, is_causal=True).squeeze(1)
    return M()


@register("sdpa_over_frequency", randn(2, 4, 30, 6), time_dim=2, tags={"attention"})
def sdpa_over_frequency():
    """Fused SDPA across frequency bins within each frame (time is a batch dim), after a causal conv: no frame mixing."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 8, (3, 1))
            self.qkv = nn.Linear(8, 24)

        def forward(self, x):                                      # (B, C, T, F)
            y = self.conv(F.pad(x, (0, 0, 2, 0))).permute(0, 2, 3, 1)        # (B, T, F, 8)
            q, k, v = self.qkv(y).unflatten(-1, (3, 2, 4)).permute(3, 0, 1, 4, 2, 5)   # 3 x (B, T, heads, F, 4)
            o = F.scaled_dot_product_attention(q, k, v)            # attention over F, per frame and head
            return o.transpose(-3, -2).flatten(-2).permute(0, 3, 1, 2)          # (B, 8, T, F)
    return M()


@register("sdpa_query_memory", randn(2, 24, 8), time_dim=1, tags={"attention"})
def sdpa_query_memory():
    """Each frame queries a learned memory of 5 slots (time on q's L dim only): pointwise in time, with a residual."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(8, 8)
            self.mem_k = nn.Parameter(torch.randn(1, 2, 5, 4))
            self.mem_v = nn.Parameter(torch.randn(1, 2, 5, 4))

        def forward(self, x):                                      # (B, T, 8)
            q = self.q(x).unflatten(-1, (2, 4)).transpose(1, 2)    # (B, heads, T, 4)
            o = F.scaled_dot_product_attention(q, self.mem_k, self.mem_v)
            return x + o.transpose(1, 2).flatten(-2)
    return M()


@register("sdpa_sliding_window", randn(2, 8, 40), tags={"attention"})
def sdpa_sliding_window():
    """Fused SDPA with a hand-built sliding-window bool mask (4 back, 2 ahead) after a conv: rewritten to window_attention."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(8, 8, 3, padding=1)
            self.qkv = nn.Linear(8, 24)

        def forward(self, x):                                      # (B, 8, T)
            y = self.conv(x).transpose(1, 2)                       # (B, T, 8)
            q, k, v = self.qkv(y).unflatten(-1, (3, 2, 4)).permute(2, 0, 3, 1, 4)   # 3 x (B, heads, T, 4)
            i = torch.arange(y.shape[1], device=x.device)
            d = i[None, :] - i[:, None]                            # j - i
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=(d >= -4) & (d <= 2))
            return (y + o.transpose(1, 2).flatten(-2)).transpose(1, 2)
    return M()


@register("sdpa_alibi_causal", randn(2, 36, 8), time_dim=1, tags={"attention"})
def sdpa_alibi_causal():
    """Causal 6-frame window with a per-head ALiBi bias (a float mask, different per head) and a scale argument."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(8, 24)
            self.register_buffer("slopes", torch.tensor([0.5, 0.25, 0.125, 0.0625]).view(4, 1, 1))

        def forward(self, x):                                      # (B, T, 8)
            q, k, v = self.qkv(x).unflatten(-1, (3, 4, 2)).permute(2, 0, 3, 1, 4)   # 3 x (B, 4 heads, T, 2)
            i = torch.arange(x.shape[1], device=x.device)
            d = (i[None, :] - i[:, None]).to(x.dtype)
            mask = (-self.slopes * d.abs()).masked_fill((d > 0) | (d < -6), float("-inf"))   # (4, T, T)
            return x + F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.4).transpose(1, 2).flatten(-2)
    return M()


@register("bad_sdpa_block_mask", randn(1, 24, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_sdpa_block_mask():
    """A block-causal (chunked) mask is bounded but not shift-invariant: not a band, refused at the SDPA node."""
    class M(nn.Module):
        def forward(self, x):
            i = torch.arange(x.shape[1]) // 4
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, attn_mask=i[None, :] <= i[:, None]).squeeze(1)
    return M()


@register("mha_time_major_banded", randn(2, 30, 8), time_dim=1, tags={"attention", "fold"})
def mha_time_major_banded():
    """nn.MultiheadAttention(batch_first=True)'s own data path, written out because fx cannot trace the module:
    time-major (T, B, E), heads folded with the batch, a banded float mask (3 back, 1 ahead), and the
    out-projection on the time-major fold (T*B, E) and back. The exported module itself: tests/test_time_major_fold.py."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(8, 24)
            self.out_proj = nn.Linear(8, 8)

        def forward(self, x):                                      # (B, T, 8)
            B, T = x.shape[0], x.shape[1]
            qkv = self.in_proj(x.transpose(0, 1)).unflatten(-1, (3, 8))           # (T, B, 3, 8)
            q, k, v = (qkv[:, :, j].reshape(T, B * 2, 4).transpose(0, 1).reshape(B, 2, T, 4) for j in range(3))
            i = torch.arange(T, device=x.device)
            d = i[None, :] - i[:, None]                            # j - i
            mask = torch.zeros_like(d, dtype=x.dtype).masked_fill(~((d >= -3) & (d <= 1)), float("-inf"))
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)           # (B, 2, T, 4)
            o = o.permute(2, 0, 1, 3).reshape(T * B, 8)            # time-major fold: row t*B + b
            return self.out_proj(o).view(T, B, 8).transpose(0, 1)
    return M()


_RET_DECAYS = [1 - 2 ** -d for d in (4, 5, 9, 10)]       # effective lengths 16, 32, 512 and 1024 frames


@register("retention_causal", randn(2, 40, 8), time_dim=1, tags={"attention", "retention"})
def retention_causal():
    """Multi-scale retention with four decays, residual and LayerNorm: an infinite receptive field in a fixed state."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ret = MultiScaleRetention(8, 4, _RET_DECAYS)
            self.norm = nn.LayerNorm(8)

        def forward(self, x):
            return self.norm(x + self.ret(x))
    return M()


@register("retention_narrowband", randn(2, 5, 30, 8), time_dim=2, tags={"attention", "retention", "speech", "no_pt2e"})
def retention_narrowband():
    """The narrow-band block of online SpatialNet with retention (oSpatialNet-ret): (B, F, T, H) with frequency folded into the
    batch, one retention over time per frequency, shared q / k, then a pointwise feed-forward.

    no_pt2e: quantized, chunking flips a rounding here (a few values off by one quantization step), because the offline scan
    sums in blocks and the stream frame by frame, and a quantize follows in float32. tests/test_retention.py pins that bound."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(8)
            self.ret = MultiScaleRetention(8, 4, _RET_DECAYS, share_qk=True)
            self.ff = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))

        def forward(self, x):                                      # (B, F, T, H)
            B, Fq, T, H = x.shape
            x = x + self.ret(self.norm(x).reshape(B * Fq, T, H)).reshape(B, Fq, T, H)
            return x + self.ff(x)
    return M()
