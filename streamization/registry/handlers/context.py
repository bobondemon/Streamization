"""The handler context: everything a handler may need about one node."""
from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torch.fx import Node
from torch.utils._pytree import tree_flatten

from ...errors import UnsupportedOpError
from ...temporal import NodeInfo


class NodeCtx:
    """Everything a handler may need about one node."""

    def __init__(self, node: Node, gm, infos: dict, runs):
        self.node = node
        self.gm = gm
        self.infos = infos
        self.runs = runs            # ShapeRuns for this node (see axis.py)

    # ---- basic ---------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.node.name

    @property
    def module(self) -> nn.Module:
        return self.gm.get_submodule(self.node.target)

    def err(self, reason: str) -> UnsupportedOpError:
        return UnsupportedOpError(self.node.name, reason)

    # ---- inputs --------------------------------------------------------------------
    def info(self, arg) -> Optional[NodeInfo]:
        if isinstance(arg, Node):
            return self.infos[arg.name]
        return None

    def in_time(self, arg) -> Optional[int]:
        """Time dim of an input node's output (None if it carries no time axis)."""
        info = self.info(arg)
        if info is None or info.spec is None:
            return None
        if info.spec.extra.get("outputs") is not None:
            raise self.err(f"input '{arg.name}' is a tuple; only getitem may consume it")
        return info.spec.out_time_dim

    def in_shape(self, arg, run: str = "base") -> Optional[tuple]:
        info = self.info(arg)
        if info is None:
            return None
        return getattr(self.infos[arg.name].spec.extra["runs"], run)

    def arg_nodes(self) -> list:
        leaves, _ = tree_flatten((self.node.args, self.node.kwargs))
        return [l for l in leaves if isinstance(l, Node)]

    def time_args(self) -> list:
        """[(node, time_dim)] for every input node that carries a time axis."""
        out = []
        for a in self.arg_nodes():
            t = self.in_time(a)
            if t is not None:
                out.append((a, t))
        return out

    # ---- outputs (from shape runs) --------------------------------------------------
    @property
    def out_shape(self):
        return self.runs.base

    @property
    def out_time_dim(self):
        return self.runs.time_dim

    @property
    def out_rank(self) -> Optional[int]:
        s = self.runs.base
        return len(s) if isinstance(s, tuple) and all(isinstance(d, int) for d in s) else None

    def arg(self, i: int, name: str = None, default=None):
        if i < len(self.node.args):
            return self.node.args[i]
        if name is not None and name in self.node.kwargs:
            return self.node.kwargs[name]
        return default
