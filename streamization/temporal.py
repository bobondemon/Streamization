"""Core data structures shared by analysis, builder, runner and report."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any, Callable, Optional, Sequence

import torch

from .errors import StaleResultError

NEG_INF = float("-inf")


class Kind(Enum):
    POINTWISE = "pointwise"   # output frame j depends only on input frame j
    LAYOUT = "layout"         # permute/view/... : pointwise but moves the time axis
    WINDOW = "window"         # conv / pool / pad : sliding window (k, s, pl, pr)
    SYNC = "sync"             # multi-input op whose inputs may be at different lags
    RNN = "rnn"               # recurrent: carries hidden state
    SCAN = "scan"             # running accumulator over time (cumsum): frame j = state + all inputs up to j
    CONVT = "convt"           # transposed conv: overlap-add
    UPSAMPLE = "upsample"     # nearest upsample by integer factor
    CROP_HEAD = "crop_head"   # x[..., c:]
    CROP_TAIL = "crop_tail"   # x[..., :-c]
    CONST = "const"           # no time axis at all


@dataclass
class TemporalSpec:
    """How one node behaves along the time axis (of its *input* tensor)."""

    kind: Kind
    time_dim: Optional[int] = None   # normalised time dim of the (first) input; None for CONST
    k_eff: int = 1                   # dilation*(k-1)+1
    s: int = 1                       # stride along time
    pl: int = 0                      # left padding along time
    pr: int = 0                      # right padding along time
    pad_value: float = 0.0           # 0 for conv/avgpool/pad, -inf for maxpool
    f: int = 1                       # upsample factor along time
    p: int = 0                       # ConvTranspose padding along time
    op: int = 0                      # ConvTranspose output_padding along time
    crop: int = 0                    # CROP_HEAD / CROP_TAIL amount
    kernel_index: Optional[int] = None   # which entry of (kH, kW) is the time entry (2d ops)
    batch_first: Optional[bool] = None   # RNN family
    out_time_dim: Optional[int] = None   # time dim of the output (LAYOUT may move it)
    recipe_args: Optional[dict] = None   # {"type": <which recipe>, **its args}; see registry/emit.py
    extra: dict = field(default_factory=dict)

    @property
    def k_fwd(self) -> int:
        """Kernel used for counting emitted frames in forward calls (prevents over-consumption when k < s)."""
        return max(self.k_eff, self.s)


def _batch_rows(d) -> int:
    """Rows per batch item of a state-shape entry: 1 for 'B', k for 'B*k' (batch merged with a k-sized dim), else 0."""
    if d == "B":
        return 1
    if isinstance(d, str) and d.startswith("B*"):
        return int(d[2:])
    return 0


@dataclass
class StateSpec:
    """One carried state tensor of the streaming graph."""

    name: str
    owner: str                        # original node name
    role: str                         # fifo | sync | tail | drop | hold | acc | h | c
    time_dim: Optional[int]           # None for RNN h/c
    shape: tuple                      # example shape with 'B' (or 'B*k') for batch and 'T' for the time entry
    dtype: torch.dtype
    init_frames: int = 0
    init_value: float = 0.0
    steady_frames: int = 0
    max_frames: int = 0
    frame_numel: int = 0              # numel of one time frame (example batch)
    init_tensor: Optional[torch.Tensor] = None   # fully specified initial value (RNN h0 constants)
    example_batch: Optional[int] = None

    @property
    def itemsize(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    @property
    def bytes_steady(self) -> int:
        return self.steady_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

    @property
    def bytes_max(self) -> int:
        return self.max_frames * self.frame_numel * self.itemsize if self.time_dim is not None else self._fixed_bytes()

    def _fixed_bytes(self) -> int:
        n = 1
        for d in self.shape:
            if isinstance(d, int):
                n *= d
            elif _batch_rows(d) and self.example_batch is not None:
                n *= self.example_batch * _batch_rows(d)
        return n * self.itemsize

    def concrete_shape(self, frames: int, batch_size: Optional[int] = None) -> tuple:
        out = []
        for d in self.shape:
            if d == "T":
                out.append(frames)
            elif _batch_rows(d):
                if batch_size is None:
                    raise ValueError(f"state '{self.name}' needs an explicit batch_size")
                out.append(batch_size * _batch_rows(d))
            else:
                out.append(d)
        return tuple(out)


@dataclass
class NodeInfo:
    """Analysis result for one node of the original graph."""

    name: str
    op: str
    target: str
    time_dim: Optional[int]
    shape: Optional[tuple]
    dtype: Optional[torch.dtype]
    spec: Optional[TemporalSpec]
    batch_dim: Optional[int] = None
    S: Optional[Fraction] = None          # net-input frames per output frame
    a: Optional[Fraction] = None          # RF start offset (net-input frames), -inf for RNN
    b: Optional[Fraction] = None          # RF end offset
    delay: Optional[Fraction] = None      # emission delay d (net-input frames): N(T) >= (T - d)/S
    counts: Optional[Any] = None          # np.ndarray N(T)
    in_frames_per_call: Optional[Fraction] = None
    out_frames_per_call: Optional[Fraction] = None
    needs_sync: bool = False
    sync_surplus: dict = field(default_factory=dict)
    states: list = field(default_factory=list)
    out_bytes_per_call: int = 0
    live_bytes_here: int = 0

    @property
    def out_time_dim(self) -> Optional[int]:
        return None if self.spec is None else self.spec.out_time_dim

    @property
    def rate(self) -> Optional[Fraction]:
        return None if self.S is None else 1 / self.S

    @property
    def rf(self) -> Optional[float]:
        if self.a is None or self.b is None:
            return None
        if self.a == NEG_INF:
            return float("inf")
        return float(self.b - self.a + 1)

    @property
    def lookahead(self) -> Optional[float]:
        return None if self.b is None else max(float(self.b), 0.0)


@dataclass
class StreamizeResult:
    forward_gm: torch.fx.GraphModule
    flush_gm: torch.fx.GraphModule
    state_specs: list
    hop: int
    min_hop: int
    analysis: Any
    example_batch: Optional[int] = None
    time_dim: int = -1
    baked: list = field(default_factory=list)    # (node, live tensor, its values when streamize computed with it)

    def check_baked(self) -> None:
        """Raise when a tensor whose *values* went into the graphs has changed since `streamize`.

        Every other parameter and buffer is shared with the model, so the stream follows it. These cannot be: a
        sub-pixel weight is the transposed conv's rearranged, a band's bias and width are read off the mask.
        """
        for node, live, then in self.baked:
            if not same_values(live, then.to(live.device, live.dtype)):
                raise StaleResultError(node, "a tensor that streamize() computed with has changed since, and the "
                                             "stream would keep using the old values; call streamize() again "
                                             "(load the weights before streamizing)")

    def init_state(self, batch_size: Optional[int] = None, device=None, dtype=None) -> list:
        self.check_baked()
        bs = batch_size if batch_size is not None else self.example_batch
        out = []
        for spec in self.state_specs:
            if spec.init_tensor is not None:
                t = spec.init_tensor.detach().clone()      # the model's own h0, read when the stream starts
            else:
                shape = spec.concrete_shape(spec.init_frames, bs)
                t = torch.full(shape, spec.init_value, dtype=spec.dtype)
            if device is not None:
                t = t.to(device)
            if dtype is not None and t.is_floating_point():
                t = t.to(dtype)
            out.append(t)
        return out

    def runner(self, **kw):
        from .runner import StreamRunner
        return StreamRunner(self, **kw)

    def export_steady(self, hop: Optional[int] = None, batch_size: Optional[int] = None, static_warmup: bool = False):
        """The forward graph specialised to steady state: fixed shapes, lengths folded to constants.

        See `streamization.steady`. Drive it with `SteadyRunner`, or `.export()` it for a backend.
        `static_warmup` also freezes each warm-up call into a static graph (`.warmup`), so a backend runs them too.
        """
        from .steady import build_steady
        return build_steady(self, hop, batch_size, static_warmup)


def same_values(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Equal shape, dtype and values, a NaN being equal to a NaN."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_meta:
        return True
    if a.layout is not torch.strided:
        a, b = a.to_dense(), b.to_dense()
    if torch.equal(a, b):
        return True
    return (a.is_floating_point() or a.is_complex()) and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)
