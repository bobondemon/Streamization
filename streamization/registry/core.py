"""Table assembly and the `extract` dispatcher.

`install_builtins` fills a Registry from the op modules and the forbidden lists. It is
order-independent by construction -- every registration declares a priority band (see
`tables`) -- so it can also be replayed into a fresh Registry.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch.nn as nn

from ..temporal import Kind, TemporalSpec
from . import pointwise, recurrent, resample, shape, window
from .context import NodeCtx
from .helpers import _const, _elementwise, _forbidden
from .names import _FORBIDDEN_FNS, _FORBIDDEN_METHODS, _FORBIDDEN_MODULES
from .pointwise import _output
from .tables import P_FORBIDDEN, P_USER, REGISTRY, Registry

_OP_MODULES = (pointwise, window, resample, recurrent, shape)


def _install_forbidden(reg: Registry) -> None:
    """Explicit rejections. They sit above the builtins so they win for the same target."""
    for f, why in _FORBIDDEN_FNS.items():
        reg.function(f, _forbidden(why), priority=P_FORBIDDEN)
    for m, why in _FORBIDDEN_METHODS.items():
        reg.method(m, _forbidden(why), priority=P_FORBIDDEN)
    for t, why in _FORBIDDEN_MODULES.items():
        reg.module(t, _forbidden(why), priority=P_FORBIDDEN)


def install_builtins(reg: Registry = REGISTRY) -> Registry:
    """Populate `reg` with every shipped handler. The loop order does not affect the result."""
    for mod in _OP_MODULES:
        mod.install(reg)
    _install_forbidden(reg)
    return reg


install_builtins()


# --------------------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------------------


def register_pointwise(target) -> None:
    """Escape hatch: declare a function / method name / module type as pointwise along time."""
    register_handler(target, _elementwise)


def register_handler(target, handler: Callable) -> None:
    """Bind `handler(ctx) -> TemporalSpec` to a function, a method name or a module type."""
    if isinstance(target, str):
        REGISTRY.method(target, handler, priority=P_USER)
    elif isinstance(target, type) and issubclass(target, nn.Module):
        REGISTRY.module(target, handler, priority=P_USER)
    else:
        REGISTRY.function(target, handler, priority=P_USER)


def _lookup_module(m: nn.Module) -> Optional[Callable]:
    return REGISTRY.lookup_module(m)


# --------------------------------------------------------------------------------------
# dispatch
# --------------------------------------------------------------------------------------


def extract(ctx: NodeCtx, reg: Registry = None) -> TemporalSpec:
    reg = REGISTRY if reg is None else reg
    n = ctx.node
    if n.op == "placeholder":
        t = ctx.runs.time_dim
        if t is None:
            return _const(ctx)
        return TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"placeholder": True})
    if n.op == "get_attr":
        return _const(ctx)
    if n.op == "output":
        return _output(ctx)
    if n.op == "call_module":
        m = ctx.module
        h = reg.lookup_module(m)
        if h is None:
            # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
            raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_function":
        h = reg.lookup_function(n.target)
        if h is None:
            raise ctx.err(f"unknown function {getattr(n.target, '__name__', n.target)}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = reg.lookup_method(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
