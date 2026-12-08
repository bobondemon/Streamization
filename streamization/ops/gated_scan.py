"""`gated_scan`: the first-order recurrence s_j = exp(la_j) * s_{j-1} + x_j, whose decay changes from frame to frame.

`linear_scan` has one decay for the whole sequence; the selective scan of Mamba (S6) needs a decay per frame and per element,
exp(delta_j * A), computed from the input. Like `linear_scan` it cannot be written with `cumsum` and pointwise ops: that needs
exp(-sum la), which overflows within a few frames once the decays are small. So it is a custom op, with

* a kernel that is exact and stable: a Hillis-Steele associative scan, log2(T) passes in which pairs (la, x) compose as
  (la2 + la1, exp(la2) * x1 + x2). It only ever forms products of decays, which underflow to 0 at worst, never overflow
  (for decays <= 1, i.e. la <= 0; a growing recurrence overflows in any form);
* a fake kernel that keeps the length symbolic, so `torch.export` leaves the time axis dynamic;
* a backward (the same recurrence run backwards for x; the carried state times the decay for la), so a model that uses it trains.

The op takes the input and the log-decay *packed* along a new leading dim, xa = stack([x, la]). The pair then reaches the op
through `torch.stack`, which the tool already aligns (a delay line if the two arrive at different lags), and the op itself has
a single time-bearing input: Kind.SCAN with one accumulator frame, like `cumsum` and `linear_scan`
(`registry/handlers/pointwise.py`). Call it through `gated_scan(x, log_decay, dim)`, which packs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _scan(x: Tensor, la: Tensor) -> Tensor:
    """s_j = exp(la_j) s_{j-1} + x_j along the last dim, from s_{-1} = 0."""
    T, k = x.shape[-1], 1
    while k < T:
        x = x + torch.exp(la) * F.pad(x[..., :-k], (k, 0))     # frames shifted in from before 0 are x = 0 ...
        la = la + F.pad(la[..., :-k], (k, 0))                   # ... and la = 0 (decay 1), the identity pair
        k *= 2
    return x


def _unpack(xa: Tensor, dim: int):
    if not xa.is_floating_point():
        raise TypeError("gated_scan needs a floating-point input")
    if xa.dim() < 2 or xa.shape[0] != 2:
        raise ValueError(f"gated_scan takes x and log_decay stacked along dim 0, got shape {tuple(xa.shape)}")
    d = dim % (xa.dim() - 1)
    return xa[0].movedim(d, -1), xa[1].movedim(d, -1), d


@torch.library.custom_op("streamization::gated_scan", mutates_args=())
def gated_scan_packed(xa: Tensor, dim: int) -> Tensor:
    """s_j = exp(la_j) * s_{j-1} + x_j along `dim` of x, from s_{-1} = 0, where xa = stack([x, la]). `dim` counts in x."""
    x, la, d = _unpack(xa, dim)
    if x.shape[-1] <= 1:                       # nothing to scan; the output must not alias the input
        return xa[0].clone()
    return _scan(x, la).movedim(-1, d).contiguous()


@gated_scan_packed.register_fake
def _(xa, dim):
    return torch.empty_like(xa[0])


def _setup_context(ctx, inputs, output):
    xa, ctx.dim = inputs
    ctx.save_for_backward(xa, output)


def _backward(ctx, grad):
    """With g_j the total gradient reaching s_j: g_j = grad_j + exp(la_{j+1}) g_{j+1} (the scan run from the last frame),
    d/dx_j = g_j, and d/dla_j = g_j * exp(la_j) * s_{j-1}."""
    xa, out = ctx.saved_tensors
    _, la, d = _unpack(xa, ctx.dim)
    gr, s = grad.movedim(d, -1), out.movedim(d, -1)
    la_next = F.pad(la[..., 1:], (0, 1))
    g = torch.flip(_scan(torch.flip(gr, [-1]), torch.flip(la_next, [-1])), [-1])
    s_prev = F.pad(s[..., :-1], (1, 0))
    gla = g * torch.exp(la) * s_prev
    return torch.stack([g.movedim(-1, d), gla.movedim(-1, d)]), None


gated_scan_packed.register_autograd(_backward, setup_context=_setup_context)

GATED_SCAN_OPS = frozenset({torch.ops.streamization.gated_scan, torch.ops.streamization.gated_scan.default})


def gated_scan(x: Tensor, log_decay: Tensor, dim: int) -> Tensor:
    """s_j = exp(log_decay_j) * s_{j-1} + x_j along `dim`, from s_{-1} = 0. x and log_decay have the same shape (expand one
    first; `broadcast_tensors` returns a tuple, which the tool does not track). Keep log_decay <= 0 (decays in (0, 1]) for
    a bounded state. Packs the pair with `torch.stack` and calls the custom op."""
    return gated_scan_packed(torch.stack([x, log_decay]), dim)
