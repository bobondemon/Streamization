"""Multi-scale retention (RetNet) in its recurrent form, built on `linear_scan` (Kind.SCAN): a whole past in a fixed-size state.

Attention cannot summarise its past, because each query weighs the keys through a softmax of its own. Retention drops the
softmax and weighs frame j, as seen from frame i, by gamma^(i-j) alone, so the sum over the past factors through a matrix:

    S_i = gamma S_{i-1} + k_i v_i^T,    n_i = gamma n_{i-1} + 1,    o_i = q_i S_i / sqrt(n_i)

one (key_dim x value_dim) matrix per head, whatever the length. Each head has its own decay gamma, so each head is one
`linear_scan` over the outer products k_i v_i^T (and one over ones for n_i). The receptive field is infinite, the state fixed,
the latency zero, as for an RNN.

`n_i = sum_{m <= i} gamma^m` is the row normalisation of RetNet's decay matrix, D_ij = gamma^(i-j) / sqrt(n_i). Implementations
trained in the chunkwise form (blocks of fixed length, a per-block scale read off the data) compute a different function: the
RMSNorm after retention cancels those scales only up to its eps, and the blocks sit at absolute positions. This module is the
recurrent form itself, so offline and stream are the same model; a checkpoint trained in the chunkwise form is not.

They are ordinary functions and modules of torch ops, traced through like any other; nothing here is special to the tool.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear_scan import linear_scan


def _check_decays(decays, num_heads) -> list:
    decays = [float(g) for g in decays]
    if isinstance(num_heads, int) and len(decays) != num_heads:   # a traced shape is not an int: the layer checked it
        raise ValueError(f"one decay per head: got {len(decays)} decays for {num_heads} heads")
    for g in decays:
        if not 0.0 < g <= 1.0:
            raise ValueError(f"a decay must be in (0, 1], got {g}")
    return decays


def retention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decays: Sequence[float],
              normalize: bool = True) -> torch.Tensor:
    """Retention of q against the keys / values of every frame so far, frame j weighted by decays[h]^(i-j) in head h.

    q, k: (..., heads, T, Dk); v: (..., heads, T, Dv), time on dim -2 (typically (B, heads, T, D)). Returns (..., heads, T, Dv).
    `normalize` divides frame i by sqrt(sum_{m <= i} gamma^m), RetNet's row normalisation of its decay matrix.
    """
    decays = _check_decays(decays, q.shape[-3])
    outs = []
    for h, g in enumerate(decays):
        qh, kh, vh = q[..., h, :, :], k[..., h, :, :], v[..., h, :, :]          # (..., T, D)
        kv = (kh.unsqueeze(-1) * vh.unsqueeze(-2)).flatten(-2)                  # (..., T, Dk * Dv): k_i v_i^T
        S = linear_scan(kv, g, -2).unflatten(-1, (kh.shape[-1], vh.shape[-1]))
        o = (qh.unsqueeze(-1) * S).sum(-2)                                     # (..., T, Dv): q_i S_i
        if normalize:
            o = o / linear_scan(torch.ones_like(kh[..., :1]), g, -2).sqrt()
        outs.append(o.unsqueeze(-3))
    return torch.cat(outs, -3)


class MultiScaleRetention(nn.Module):
    """RetNet's multi-scale retention over (B, T, E) (batch_first), in its recurrent form; streams as a model.

    q / k / v / gate / output projections without bias; k scaled by key_dim^-0.5 (or `share_qk`: k is q, unscaled); retention
    with one decay per head; an RMSNorm over each head's values (no affine); output = out_proj(silu(gate) * heads).
    `value_factor` widens the values to value_factor * embed_dim. The parameter names follow the RetNet / NBSS layer
    (`q_proj`, `k_proj`, `v_proj`, `g_proj`, `out_proj`), so their state dicts load, but see the module docstring: weights trained
    in the chunkwise form give a different function here. A decay is often written 1 - 2^-d (d = 5 gives 0.96875, an effective
    length of 32 frames). State: one key_dim x head_dim matrix and one scalar per head.
    """

    def __init__(self, embed_dim: int, num_heads: int, decays: Sequence[float], value_factor: int = 2, share_qk: bool = False,
                 eps: float = 1e-6):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.decays = _check_decays(decays, num_heads)
        self.embed_dim, self.num_heads, self.share_qk, self.eps = embed_dim, num_heads, share_qk, eps
        self.key_dim = embed_dim // num_heads
        self.head_dim = embed_dim * value_factor // num_heads
        self.scaling = self.key_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = None if share_qk else nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * self.head_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, h = x.shape[0], x.shape[1], self.num_heads

        def heads(t, d):                                      # (B, T, h * d) -> (B, h, T, d)
            return t.reshape(B, T, h, d).transpose(1, 2)

        q = heads(self.q_proj(x), self.key_dim)
        k = q if self.share_qk else heads(self.k_proj(x) * self.scaling, self.key_dim)
        o = retention(q, k, heads(self.v_proj(x), self.head_dim), self.decays)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps)     # RMSNorm over each head's values
        o = o.transpose(1, 2).reshape(B, T, h * self.head_dim)
        return self.out_proj(F.silu(self.g_proj(x)) * o)
