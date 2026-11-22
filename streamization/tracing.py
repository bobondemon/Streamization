"""Symbolic tracing that remembers augmented assignments.

`a += b` on a tensor writes into `a`, but an fx Proxy has no `__iadd__`, so Python falls back to `a + b` and the
write disappears from the graph: another name or view of `a` then reads the old values, and the traced graph itself
disagrees with the model. The same out-of-place node is recorded here, marked, so that `inplace.out_of_place` can
refuse it exactly when somebody else reads that memory afterwards. A graph the caller traced has no such mark.
"""
from __future__ import annotations

import operator

import torch.fx as fx
import torch.nn as nn
from torch.fx.proxy import Attribute

AUGMENTED = "augmented_assignment"


class _Augmented:
    def __getattr__(self, k: str):
        return _Attribute(self, k)                # `v = x.mT; v += 1` is a write as well


def _record(op):
    def impl(self, other):
        proxy = self.tracer.create_proxy("call_function", op, (self, other), {})
        proxy.node.meta[AUGMENTED] = True
        return proxy
    return impl


for _name, _op in (("add", operator.add), ("sub", operator.sub), ("mul", operator.mul), ("truediv", operator.truediv),
                   ("floordiv", operator.floordiv), ("mod", operator.mod), ("pow", operator.pow),
                   ("and", operator.and_), ("or", operator.or_), ("xor", operator.xor),
                   ("lshift", operator.lshift), ("rshift", operator.rshift)):       # not `@=`: it rebinds the name
    setattr(_Augmented, f"__i{_name}__", _record(_op))


class _Proxy(_Augmented, fx.Proxy):
    pass


class _Attribute(_Augmented, Attribute):
    pass


class _Tracer(fx.Tracer):
    def proxy(self, node: fx.Node) -> fx.Proxy:
        return _Proxy(node, self)


def symbolic_trace(model: nn.Module) -> fx.GraphModule:
    """`fx.symbolic_trace(model)`, with the augmented assignments marked."""
    tracer = _Tracer()
    graph = tracer.trace(model)
    return fx.GraphModule(tracer.root, graph, type(model).__name__)
