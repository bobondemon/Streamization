"""Table assembly and the `extract` dispatcher.

`install_builtins` fills a Registry from both halves -- the `handlers` modules and the
`recipes` ones -- plus the forbidden lists. It is order-independent by construction, since
every registration declares a priority band (see `tables`), so it can also be replayed
into a fresh Registry.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator, Optional

import torch
import torch.nn as nn

from ..temporal import Kind, TemporalSpec
from .handlers import aten, pointwise, quant, recurrent, resample, shape, window
from .handlers.context import NodeCtx
from .handlers.helpers import const_spec, elementwise_spec, forbidden
from .handlers.names import _FORBIDDEN_FNS, _FORBIDDEN_METHODS, _FORBIDDEN_MODULES
from .handlers.pointwise import _output
from .recipes import builtin
from .tables import P_FORBIDDEN, P_USER, REGISTRY, Registry

_HANDLER_MODULES = (pointwise, window, resample, recurrent, shape, aten, quant)
_RECIPE_MODULES = (builtin,)
_OP_MODULES = _HANDLER_MODULES + _RECIPE_MODULES   # every module install_builtins walks


def _install_forbidden(reg: Registry) -> None:
    """Explicit rejections. They sit above the builtins so they win for the same target."""
    for f, why in _FORBIDDEN_FNS.items():
        reg.function(f, forbidden(why), priority=P_FORBIDDEN)
    for m, why in _FORBIDDEN_METHODS.items():
        reg.method(m, forbidden(why), priority=P_FORBIDDEN)
    for t, why in _FORBIDDEN_MODULES.items():
        reg.module(t, forbidden(why), priority=P_FORBIDDEN)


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


def _register(reg: Registry, target, handler: Callable, priority: int) -> None:
    """File `target` under the table its type calls for.

    A tuple of nn.Module subclasses is a module entry, not a function one: the module table
    stores tuples itself (the unary-activation sweep is one), so `(A, B)` must not fall
    through to the function table, where it could never match.
    """
    if isinstance(target, str):
        reg.method(target, handler, priority=priority)
    elif _is_module_target(target):
        reg.module(target, handler, priority=priority)
    else:
        reg.function(target, handler, priority=priority)


def _is_module_target(target) -> bool:
    ts = target if isinstance(target, tuple) else (target,)
    return bool(ts) and all(isinstance(t, type) and issubclass(t, nn.Module) for t in ts)


def register_pointwise(target, *, priority: int = P_USER):
    """Declare a function / method name / module type pointwise along time.

    Accepts a tuple of module types too. Returns `target`, so it also works as a decorator:

        @register_pointwise
        class Swish(nn.Module): ...
    """
    _register(REGISTRY, target, elementwise_spec, priority)
    return target


def register_handler(target, handler: Callable, *, priority: int = P_USER) -> None:
    """Bind `handler(ctx) -> TemporalSpec` to a function, a method name or a module type."""
    _register(REGISTRY, target, handler, priority)


def handler_for(target, *, priority: int = P_USER):
    """Decorator form of register_handler.

        @handler_for(CausalAvgPool1d)
        def causal_avg_spec(ctx): ...
    """
    def deco(handler: Callable) -> Callable:
        _register(REGISTRY, target, handler, priority)
        return handler
    return deco


@contextmanager
def scoped(reg: Registry = None) -> Iterator[Registry]:
    """Undo every registration made inside the block, handlers and recipes alike.

    Registration is otherwise global and permanent, which makes a test that registers an op
    change every later test in the session. Restores on the way out even if the body raises.
    Not thread-safe -- neither is registering without it.
    """
    reg = REGISTRY if reg is None else reg
    snap = reg.snapshot()
    try:
        yield reg
    finally:
        reg.restore(snap)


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
            return const_spec(ctx)
        return TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t, extra={"placeholder": True})
    if n.op == "get_attr":
        return const_spec(ctx)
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
            name = str(n.target) if isinstance(n.target, torch._ops.OpOverload) else getattr(n.target, "__name__", n.target)
            raise ctx.err(f"unknown function {name}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = reg.lookup_method(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
