"""Mamba (S6) in its recurrent form: the selective scan on `gated_scan` (Kind.SCAN), the short conv causal by left padding.

The selective scan of a channel e with state size N is, per frame j,

    h_j = exp(delta_j * A_e) * h_{j-1} + delta_j * B_j * u_j        (N values per channel)
    y_j = C_j . h_j + D_e * u_j

with delta_j, B_j and C_j computed from the input: the decay changes from frame to frame, so it is a `gated_scan`, not a
`linear_scan`. Unlike RetNet's chunkwise form, mamba_ssm's CUDA kernel computes this very recurrence (it only fuses it), so
a checkpoint trained with it gives the same function here, up to float rounding.

`Mamba` mirrors `mamba_ssm.Mamba` (v1, `mamba_ssm/modules/mamba_simple.py`): the same constructor arguments, parameter
names and initialisation, so its state dict loads. Written for the tool, it differs in form only:

* the short conv pads the left only, where mamba_ssm pads both sides and drops the tail (`conv1d(x)[..., :seqlen]`). Same
  output; but a dropped tail makes the stream hold that many frames until it knows they are not the last ones, a delay of
  `d_conv - 1` frames for a conv that is causal anyway;
* the in / x projections are split with slices (the tool refuses `split` / `chunk`), and no einops;
* there is no `inference_params` / `step()`: streaming is what `streamize` builds from this forward.

The cost is memory offline: the scan materialises h, `d_state` values per channel and frame, where the CUDA kernel keeps it in
registers. A stream holds one frame of h per channel (`d_inner * d_state`) plus `d_conv - 1` input frames for the conv.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .gated_scan import gated_scan


def selective_scan(u: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Optional[Tensor] = None,
                   z: Optional[Tensor] = None, delta_bias: Optional[Tensor] = None, delta_softplus: bool = False) -> Tensor:
    """Mamba's selective scan, time on dim -2: u, delta, z (..., L, E); A (E, N); B, C (..., L, N); D, delta_bias (E,).

    The arguments of `mamba_ssm.selective_scan_fn` with time and channels swapped ((..., L, E) for its (B, E, L)), and real
    A, B, C only. Returns (..., L, E): y = C . h + D u, times silu(z) when z is given.
    """
    if delta_bias is not None:
        delta = delta + delta_bias
    if delta_softplus:
        delta = F.softplus(delta)
    log_decay = delta.unsqueeze(-1) * A                                   # (..., L, E, N), <= 0 for A < 0
    inp = (delta * u).unsqueeze(-1) * B.unsqueeze(-2)                     # (..., L, E, N)
    h = gated_scan(inp, log_decay, -3)
    y = (h * C.unsqueeze(-2)).sum(-1)
    if D is not None:
        y = y + u * D
    if z is not None:
        y = y * F.silu(z)
    return y


class Mamba(nn.Module):
    """The Mamba block of `mamba_ssm.Mamba` (v1) on (B, L, d_model), in a form the tool streams. See the module docstring.

    `use_fast_path`, `layer_idx`, `device` and `dtype` are accepted so the constructor call of mamba_ssm works unchanged;
    the first two do nothing here.
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank="auto",
                 dt_min: float = 0.001, dt_max: float = 0.1, dt_init: str = "random", dt_scale: float = 1.0,
                 dt_init_floor: float = 1e-4, conv_bias: bool = True, bias: bool = False, use_fast_path: bool = True,
                 layer_idx=None, device=None, dtype=None):
        factory = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.layer_idx = layer_idx

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **factory)
        # padding as in mamba_ssm, for the same module; forward pads the left only
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1, bias=conv_bias, **factory)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False, **factory)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory)
        # mamba_ssm's initialisation, so a model built with this layer trains like one built with mamba_ssm
        std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -std, std)
        else:
            raise NotImplementedError(dt_init)
        dt = torch.exp(torch.rand(self.d_inner, **factory) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))      # softplus(bias) = dt
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))                              # S4D-real: A = -(1 .. d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **factory)

    def forward(self, hidden_states: Tensor) -> Tensor:
        E, N, R = self.d_inner, self.d_state, self.dt_rank
        xz = self.in_proj(hidden_states)                                     # (B, L, 2E)
        x, z = xz[..., :E], xz[..., E:]
        x = F.conv1d(F.pad(x.transpose(-1, -2), (self.d_conv - 1, 0)), self.conv1d.weight, self.conv1d.bias, groups=E)
        x = F.silu(x).transpose(-1, -2)                                      # (B, L, E)
        dbc = self.x_proj(x)
        dt, B, C = dbc[..., :R], dbc[..., R:R + N], dbc[..., R + N:]
        y = selective_scan(x, self.dt_proj(dt), -torch.exp(self.A_log), B, C, self.D, z=z, delta_softplus=True)
        return self.out_proj(y)
