"""Attention over a bounded window of frames, built from ops the tool streams exactly (`F.pad` and `Tensor.unfold`: Kind.WINDOW).

Frame i attends to the keys of frames i - past .. i + future (those that exist). The softmax runs over the *window* dimension,
not over time, so it is pointwise in time; no new Kind is involved. The window of keys and values is what the streaming graph
keeps between chunks, `past + future` frames of them: a bounded state, which is why only a bounded window is offered. Plain
causal attention (`past=None`) is exact too, but its cache grows with the sequence, so it is refused rather than approximated.

Padding frames must not be attended to. A zero key scores 0 and would take softmax weight from the real keys, so a `valid`
channel (ones for real frames) is padded and windowed the same way as the keys, and the padded slots are masked with -inf.
Every window contains the frame itself, so no row is ever fully masked.

They are ordinary functions and modules of torch ops, traced through like any other; nothing here is special to the tool.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _check_window(past, future) -> None:
    for name, v in (("past", past), ("future", future)):
        if v is None:
            raise ValueError(f"{name}=None is an unbounded window: its KV cache grows with the sequence, so it cannot be "
                             "streamed in bounded memory; give a finite number of frames")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{name} must be a non-negative int number of frames, got {v!r}")


def window_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, past: int, future: int = 0,
                     bias: Optional[torch.Tensor] = None, scale: Optional[float] = None) -> torch.Tensor:
    """Scaled dot-product attention of q against the keys / values within `past` frames back and `future` frames ahead.

    q, k, v: (..., T, D), time on dim -2 (typically (B, heads, T, D)). Returns (..., T, D).
    future > 0 makes the stream answer each frame `future` frames late, like a convolution with that much lookahead.
    bias: an additive score per relative offset j - i = -past .. future, shape (..., past + future + 1), broadcast
    over the leading dims of q (a relative-position bias such as ALiBi; -inf drops that offset, but keep offset 0,
    index `past`, finite or the first / last frames have nothing to attend to). scale: as in
    F.scaled_dot_product_attention, default 1 / sqrt(D).
    """
    _check_window(past, future)
    width = past + future + 1
    if scale is None:
        scale = q.shape[-1] ** -0.5                            # a shape-derived int op, which the tool folds away

    def windows(t):                                           # (..., T, D) -> (..., T, D, width)
        return F.pad(t, (0, 0, past, future)).unfold(-2, width, 1)

    valid = windows(torch.ones_like(k[..., :1]))               # (..., T, 1, width): 0 where the window hangs off the ends
    scores = (q.unsqueeze(-1) * windows(k)).sum(-2) * scale    # (..., T, width)
    if bias is not None:
        scores = scores + bias.unsqueeze(-2)                   # the same bias for every frame: shift-invariant
    scores = scores.masked_fill(valid.squeeze(-2) == 0, float("-inf"))
    weights = torch.softmax(scores, -1)
    return (weights.unsqueeze(-2) * windows(v)).sum(-1)


class WindowAttention(nn.Module):
    """Multi-head self-attention over (B, T, E) restricted to a window of `past` frames back and `future` ahead (batch_first).

    The windowed counterpart of `nn.MultiheadAttention`, which streams as a model: `streamize(model, x, time_dim=1)`.
    State: the last `past + future` projected keys / values. `future` frames of lookahead delay the output by that many frames.
    """

    def __init__(self, embed_dim: int, num_heads: int, past: int, future: int = 0, bias: bool = True):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        _check_window(past, future)
        self.embed_dim, self.num_heads, self.past, self.future = embed_dim, num_heads, past, future
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, d = self.num_heads, self.embed_dim // self.num_heads

        def heads(t):                                          # (B, T, E) -> (B, heads, T, D)
            return t.reshape(x.shape[0], x.shape[1], h, d).transpose(1, 2)

        y = window_attention(heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x)), self.past, self.future)
        return self.out_proj(y.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.embed_dim))
