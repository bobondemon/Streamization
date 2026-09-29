"""`streamization::linear_scan`: the first-order recurrence s_j = decay * s_{j-1} + x_j along one dim, as an opaque op.

It is what an exponential moving average is made of (`ops.layers.ExponentialMovingAverage`), and `cumsum` is the special case
decay = 1. The recurrence cannot be written with `cumsum` and a few pointwise ops: that needs `decay ** -j`, which
overflows within a few thousand frames -- and a stream has no length bound. So it is a custom op, with

* a kernel that is exact and stable: blocks of `BLOCK` frames, a decay-Toeplitz matmul inside each block, and the carry
  passed from block to block (the largest power ever formed is `decay ** BLOCK`, which only underflows to 0);
* a fake kernel that keeps the length symbolic, so `torch.export` leaves the time axis dynamic (as `streamization/rnn_ops.py` does for RNNs, though those ops are internal to `export_for_streaming` and this one is called by models);
* a backward that is the same recurrence run backwards, so a model that uses it trains.

The registry handles the op like `cumsum` along time: Kind.SCAN, one accumulator frame (`registry/handlers/pointwise.py`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

BLOCK = 64


def _scan(x: Tensor, decay: float, dim: int) -> Tensor:
    if not x.is_floating_point():
        raise TypeError("linear_scan needs a floating-point input")
    if decay == 1.0:
        return torch.cumsum(x, dim)
    xm = x.movedim(dim, -1)
    T = xm.shape[-1]
    if T == 0:
        return x.clone()
    nb = -(-T // BLOCK)
    blocks = F.pad(xm, (0, nb * BLOCK - T)).reshape(*xm.shape[:-1], nb, BLOCK)
    k = torch.arange(BLOCK, device=x.device)
    lag = (k[:, None] - k[None, :]).clamp(min=0).to(x.dtype)                    # M[i, j] = decay^(i-j) for i >= j
    toeplitz = torch.where(k[:, None] >= k[None, :], torch.pow(torch.as_tensor(decay, dtype=x.dtype, device=x.device), lag), 0.0)
    local = blocks @ toeplitz.T.to(x.dtype)                                     # each block scanned from a zero state
    into_block = torch.pow(torch.as_tensor(decay, dtype=x.dtype, device=x.device), (k + 1).to(x.dtype))   # decay^(i+1) * carry
    outs, carry = [], torch.zeros_like(local[..., 0, 0])
    for b in range(nb):
        out = local[..., b, :] + carry.unsqueeze(-1) * into_block
        outs.append(out)
        carry = out[..., -1]
    y = torch.stack(outs, dim=-2).reshape(*xm.shape[:-1], nb * BLOCK)[..., :T]
    return y.movedim(-1, dim)


@torch.library.custom_op("streamization::linear_scan", mutates_args=())
def linear_scan(x: Tensor, decay: float, dim: int) -> Tensor:
    """s_j = decay * s_{j-1} + x_j along `dim`, from s_{-1} = 0. `decay` in [0, 1]; 1 is `cumsum`."""
    return _scan(x, decay, dim)


@linear_scan.register_fake
def _(x, decay, dim):
    return torch.empty_like(x)


def _setup_context(ctx, inputs, output):
    _, ctx.decay, ctx.dim = inputs


def _backward(ctx, grad):
    """d s_i / d x_j = decay^(i-j) for i >= j: the recurrence run from the last frame to the first."""
    return torch.flip(_scan(torch.flip(grad, [ctx.dim]), ctx.decay, ctx.dim), [ctx.dim]), None, None


linear_scan.register_autograd(_backward, setup_context=_setup_context)

LINEAR_SCAN_OPS = frozenset({torch.ops.streamization.linear_scan, torch.ops.streamization.linear_scan.default})
