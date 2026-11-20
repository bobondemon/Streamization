"""Attention over a bounded window (`WindowAttention` / `window_attention`), and the attention forms that stay refused."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import UnsupportedOpError, WindowAttention, window_attention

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
