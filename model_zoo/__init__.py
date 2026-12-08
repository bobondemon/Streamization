"""Model zoo: a fixed collection of models used to validate streamization."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn as nn


@dataclass
class ZooEntry:
    name: str
    build: Callable[[], nn.Module]          # returns an eval() module with a fixed seed
    example_input: Callable[[], torch.Tensor]
    time_dim: int = -1
    tags: set = field(default_factory=set)
    expect_error: Optional[type] = None     # exception type expected from streamize()
    batch_dim: Optional[int] = 0
    hops: Optional[list] = None             # override the default hop set (slow / large models)
    length_step: Optional[int] = None       # passed to streamize() for models valid only at L0 + k*P
    dtype: Optional[torch.dtype] = torch.float64   # dtype of the equivalence check; None = the model's own


class ZooUnavailable(Exception):
    """Raised by build() when a model needs external weights / packages that are not available."""

    def __repr__(self) -> str:
        return f"ZooEntry({self.name})"


ZOO: list[ZooEntry] = []


def register(name: str, example_input, time_dim: int = -1, tags=(), expect_error=None, batch_dim=0, hops=None, length_step=None,
             dtype=torch.float64):
    def deco(build):
        def seeded_build():
            torch.manual_seed(0)
            return build().eval()
        ZOO.append(ZooEntry(name, seeded_build, example_input, time_dim, set(tags), expect_error, batch_dim, hops, length_step, dtype))
        return build
    return deco


def by_name(name: str) -> ZooEntry:
    for e in ZOO:
        if e.name == name:
            return e
    raise KeyError(name)


class Seq(nn.Module):
    """nn.Sequential wrapper with a stable node naming (body_0, body_1, ...)."""

    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)

    def forward(self, x):
        return self.body(x)


def randn(*shape):
    return lambda: torch.randn(*shape)


from . import conv, pool, residual, layout, rnn, upsample, speech, unsupported, pretrained_demucs, pretrained_gtcrn, rf_backbones, dbmif, norms_and_factories, cumulative, attention, positions, ssm  # noqa: E402,F401  (registers models)
