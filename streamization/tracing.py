"""Symbolic tracing that remembers augmented assignments, and the tensors whose values it froze.

`a += b` on a tensor writes into `a`, but an fx Proxy has no `__iadd__`, so Python falls back to `a + b` and the
write disappears from the graph: another name or view of `a` then reads the old values, and the traced graph itself
disagrees with the model. The same out-of-place node is recorded here, marked, so that `inplace.out_of_place` can
refuse it exactly when somebody else reads that memory afterwards. A graph the caller traced has no such mark.

A buffer is no Proxy while fx traces, so whatever the model computes from buffers alone (`-self.slopes`,
`float(self.alpha)`, `if self.flag`) is computed once and left in the graph as a constant. `_FrozenValues` notes
those buffers, so that `StreamizeResult.check_baked` can tell when they changed afterwards. A view of a buffer
(`self.table[:, :4]`) shares its memory, follows it, and is not noted.
"""
from __future__ import annotations

import operator
from typing import Optional

import torch
import torch.fx as fx
import torch.nn as nn
from torch.fx.proxy import Attribute
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten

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


_READS_TO_PYTHON = {"item", "tolist", "numpy", "__array__", "__bool__", "__float__", "__int__", "__index__",
                    "__complex__", "equal", "allclose", "is_nonzero", "__contains__"}
_READS_SHAPE = {"zeros_like", "ones_like", "full_like", "empty_like", "rand_like", "randn_like", "new_zeros",
                "new_ones", "new_full", "new_empty"}


def _storage(t) -> Optional[int]:
    try:
        return t.untyped_storage()._cdata
    except (RuntimeError, NotImplementedError, ValueError):
        return None


class _FrozenValues(TorchFunctionMode):
    """While tracing: the model's tensors that an op without any Proxy read values from."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.owner: dict = {}        # storage -> [(qualified name, tensor)]
        self.frozen: dict = {}       # id(tensor) -> (qualified name, tensor)
        for prefix, m in model.named_modules():
            attrs = [(k, v) for k, v in vars(m).items() if isinstance(v, torch.Tensor)]
            for name, t in [*m.named_parameters(recurse=False), *m.named_buffers(recurse=False), *attrs]:
                s = _storage(t)
                if s is not None:
                    self.owner.setdefault(s, []).append((f"{prefix}.{name}" if prefix else name, t))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        leaves = tree_flatten((args, kwargs))[0]
        if any(isinstance(v, fx.Proxy) for v in leaves):
            return result                         # recorded in the graph
        read = {_storage(v) for v in leaves if isinstance(v, torch.Tensor)} & set(self.owner)
        if not read:
            return result
        name = getattr(func, "__name__", "")
        made = [v for v in tree_flatten(result)[0] if isinstance(v, torch.Tensor)]
        if name == "__setitem__":                 # returns None, having written into its first operand
            made = [args[0]]
        if name in _READS_TO_PYTHON:
            values = read
        elif made and name not in _READS_SHAPE:
            values = read - {_storage(v) for v in made}        # a view of the operand stays live
        else:
            return result                         # shape, dtype, device
        for s in values:
            self.frozen.update((id(t), (n, t)) for n, t in self.owner[s])
        return result


class _Tracer(fx.Tracer):
    def proxy(self, node: fx.Node) -> fx.Proxy:
        return _Proxy(node, self)


def symbolic_trace(model: nn.Module, baked: Optional[list] = None) -> fx.GraphModule:
    """`fx.symbolic_trace(model)`, with the augmented assignments marked.

    `baked` (a list) receives the (qualified name, tensor) pairs of the model whose values the trace froze.
    """
    tracer = _Tracer()
    if baked is None or not isinstance(model, nn.Module):
        graph = tracer.trace(model)
    else:
        with _FrozenValues(model) as values:
            graph = tracer.trace(model)
        baked += values.frozen.values()
    return fx.GraphModule(tracer.root, graph, type(model).__name__)
