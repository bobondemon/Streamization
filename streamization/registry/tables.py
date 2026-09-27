"""The dispatch tables, with precedence expressed as data rather than as source order.

Three tables decide which handler runs for a node: `functions` keyed by the called object,
`methods` keyed by the method name, and `modules`, a list matched in order with `isinstance`
so subclasses hit too. The two dicts are "last write wins" and the list is "first match
wins" -- opposite conventions, and both used to depend on the order the registrations
happened to run in.

A priority band replaces that. Every registration declares one, and the tables resolve by
band, so `install_builtins` may run its op modules in any order and produce the same result:

    P_USER       register_pointwise / register_handler -- always wins
    P_FORBIDDEN  explicit rejections, so they beat a generic handler for the same type
    P_BUILTIN    the shipped per-op handlers
    P_FALLBACK   the broad name sweeps (the unary/binary/layout lists, the activation tuple)
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import torch.nn as nn

P_USER = 10
P_FORBIDDEN = 20
P_BUILTIN = 30
P_FALLBACK = 40


class _Entry(NamedTuple):
    priority: int
    seq: int
    handler: Callable


class _ModuleEntry(NamedTuple):
    priority: int
    seq: int
    types: tuple
    handler: Callable


class Registry:
    """The three handler dispatch tables plus the recipe table.

    The first three answer "which handler runs for this node" and are keyed on what the fx
    node calls. `recipes` answers the later question "which emitter runs for this spec" and
    is keyed on (Kind, the type tag the handler wrote onto spec.compute) -- a different
    stage, not a fourth flavour of the same lookup.
    """

    def __init__(self) -> None:
        self.functions: dict = {}
        self.methods: dict = {}
        self.modules: list = []
        self.recipes: dict = {}
        self._seq = 0

    def _next(self) -> int:
        self._seq += 1
        return self._seq

    # ---- registration --------------------------------------------------------------
    def _put(self, table: dict, key, handler, priority: int) -> None:
        cur = table.get(key)
        if cur is None or priority <= cur.priority:
            table[key] = _Entry(priority, self._next(), handler)

    def function(self, target, handler, *, priority: int = P_BUILTIN) -> None:
        self._put(self.functions, target, handler, priority)

    def method(self, name: str, handler, *, priority: int = P_BUILTIN) -> None:
        self._put(self.methods, name, handler, priority)

    def module(self, types, handler, *, priority: int = P_BUILTIN) -> None:
        """Bind a handler to an nn.Module subclass, or to a tuple of them."""
        ts = types if isinstance(types, tuple) else (types,)
        for i, e in enumerate(self.modules):
            if e.types == ts and e.priority == priority:
                self.modules[i] = _ModuleEntry(priority, e.seq, ts, handler)
                return
        self.modules.append(_ModuleEntry(priority, self._next(), ts, handler))
        # Later registrations win inside a band, which is what MODULE_TABLE.insert(0, ...)
        # used to give: registering a corrected handler for a type must override the first
        # one even when the two entries are not the same set of types.
        self.modules.sort(key=lambda e: (e.priority, -e.seq))

    def recipe(self, kind, type_name: str, recipe, *, priority: int = P_BUILTIN) -> None:
        """Bind an emit recipe to the (Kind, type tag) a handler puts on its spec."""
        self._put(self.recipes, (kind, type_name), recipe, priority)

    # ---- lookup --------------------------------------------------------------------
    def lookup_function(self, target) -> Optional[Callable]:
        e = self.functions.get(target)
        return None if e is None else e.handler

    def lookup_method(self, name: str) -> Optional[Callable]:
        e = self.methods.get(name)
        return None if e is None else e.handler

    def lookup_module(self, m: nn.Module) -> Optional[Callable]:
        for e in self.modules:
            if isinstance(m, e.types):
                return e.handler
        return None

    def lookup_recipe(self, kind, type_name: str) -> Optional[Callable]:
        e = self.recipes.get((kind, type_name))
        return None if e is None else e.handler

    # ---- views (for tests and introspection) ----------------------------------------
    def function_table(self) -> dict:
        return {k: e.handler for k, e in self.functions.items()}

    def method_table(self) -> dict:
        return {k: e.handler for k, e in self.methods.items()}

    def module_table(self) -> list:
        return [(e.types, e.handler) for e in self.modules]

    # ---- snapshot / restore ---------------------------------------------------------
    def snapshot(self) -> tuple:
        return (dict(self.functions), dict(self.methods), list(self.modules),
                dict(self.recipes), self._seq)

    def restore(self, snap: tuple) -> None:
        self.functions, self.methods, modules, self.recipes, self._seq = (
            dict(snap[0]), dict(snap[1]), list(snap[2]), dict(snap[3]), snap[4])
        self.modules = modules


REGISTRY = Registry()
