"""The recipe registry: how a spec's op is re-emitted on a buffered chunk.

A handler says *what* an op does to the time axis (a TemporalSpec); a recipe says *how* to
compute it once the builder has assembled the input. They are the two halves of teaching
the library a new op, and both are registrable, so neither needs a library edit.

The split is narrow on purpose. For a WINDOW op the builder concatenates the FIFO with the
new chunk, right-pads it to at least k_eff, calls the recipe, then narrows the result and
updates the state. The recipe only maps *prepared input node -> output node*: it never sees
state, lengths, or whether this is the forward or the flush graph.

Recipes are keyed by (Kind, spec.recipe_args["type"]) -- the tag the handler wrote -- and
return:

    WINDOW     a Node -- the full, un-narrowed output
    UPSAMPLE   a Node
    CONVT      a ConvtOut, because the bias must be added after the overlap-add, not inside
"""
from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

import torch.nn as nn
from torch.fx import Graph, Node

from ...errors import UnsupportedOpError
from ...temporal import Kind, TemporalSpec
from ..tables import P_USER, REGISTRY, Registry


class ConvtOut(NamedTuple):
    """A transposed-conv recipe's result: the unbiased output plus how to add the bias."""

    full: Node
    bias: nn.Module
    bias_args: tuple = ()


class EmitCtx:
    """Everything a recipe may need from the builder, and nothing more.

    `root` is deliberately not exposed: build_graphs runs two builders over one shared
    module dict, so a recipe writing a fixed name would collide between the forward and the
    flush graph. Use new_module, which uniquifies. For the same reason a recipe must never
    mutate a submodule of the original graph -- it runs twice. Wrap instead.
    """

    def __init__(self, builder, node: Node, spec: TemporalSpec, x: Node, src: Node = None):
        self._b = builder
        self.node = node
        self.spec = spec
        self.x = x                      # prepared input: the padded FIFO (WINDOW) or x1
        self.src = src                  # the time-bearing input node of the original graph

    # ---- shortcuts -----------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.node.name

    @property
    def target(self):
        return self.node.target

    @property
    def recipe_args(self) -> dict:
        """The note the handler left on the spec: this recipe's own arguments."""
        return self.spec.recipe_args

    @property
    def ki(self) -> Optional[int]:
        """Which entry of (kH, kW) is the time entry. None for the pure-FIFO pad recipe."""
        return self.spec.kernel_index

    @property
    def final(self) -> bool:
        return self._b.final

    @property
    def graph(self) -> Graph:
        return self._b.g

    # ---- modules --------------------------------------------------------------------
    def module(self) -> nn.Module:
        return self._b.gm.get_submodule(self.node.target)

    def submodule(self, target: str) -> nn.Module:
        return self._b.gm.get_submodule(target)

    def new_module(self, name: str, m: nn.Module) -> str:
        """Install a wrapper module under a unique name and return it."""
        return self._b.new_module(name, m)

    def keep_module(self, target: str) -> str:
        """Carry the original submodule over to the streaming graph unchanged."""
        self._b.root[target] = self._b.gm.get_submodule(target)
        return target

    # ---- graph ----------------------------------------------------------------------
    def lookup(self, n: Node) -> Node:
        return self._b.lookup(n)

    def value(self, v: Any):
        """lookup(v) for a graph node, v itself for a literal (a float, or bias=None)."""
        return self._b.lookup(v) if isinstance(v, Node) else v

    def call_module(self, name: str, args: tuple) -> Node:
        return self._b.g.call_module(name, args)

    def call_function(self, fn, args: tuple, kwargs: dict = None) -> Node:
        return self._b.g.call_function(fn, args, kwargs)

    def copy_node(self, local: dict) -> Node:
        """Re-emit the original node with some inputs substituted."""
        return self._b._copy_with(self.node, local)

    def size(self, x: Node, dim: int) -> Node:
        """A live `x.size(dim)` node -- a length that changes from call to call."""
        return self._b.size(x, dim)

    def create_node(self, args: tuple, kwargs: dict = None) -> Node:
        """Re-emit the original node's op with new arguments (same op kind and target)."""
        n = self.node
        new = self._b.g.create_node(n.op, n.target, args, kwargs if kwargs is not None else {}, n.name)
        new.meta = dict(n.meta)
        return new

    def err(self, reason: str) -> UnsupportedOpError:
        return UnsupportedOpError(self.node.name, reason)


# --------------------------------------------------------------------------------------
# registration and lookup
# --------------------------------------------------------------------------------------


def register_recipe(kind: Kind, type_name: str, recipe: Callable, *,
                    priority: int = P_USER, reg: Registry = None) -> None:
    """Bind a recipe to the recipe_args["type"] a handler puts on its spec."""
    (REGISTRY if reg is None else reg).recipe(kind, type_name, recipe, priority=priority)


def recipe_for(kind: Kind, type_name: str, *, priority: int = P_USER, reg: Registry = None):
    """Decorator form of register_recipe -- the emit-half counterpart of handler_for."""
    def deco(recipe: Callable) -> Callable:
        register_recipe(kind, type_name, recipe, priority=priority, reg=reg)
        return recipe
    return deco


def lookup_recipe(kind: Kind, spec: TemporalSpec, node: Node, reg: Registry = None) -> Callable:
    c = spec.recipe_args or {}
    typ = c.get("type")
    recipe = (REGISTRY if reg is None else reg).lookup_recipe(kind, typ)
    if recipe is None:
        raise UnsupportedOpError(node.name, f"unknown {kind.value} recipe {typ}")
    return recipe
