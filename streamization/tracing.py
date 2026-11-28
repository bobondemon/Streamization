"""Symbolic tracing that remembers augmented assignments, and the tensors whose values it froze.

`a += b` on a tensor writes into `a`, but an fx Proxy has no `__iadd__`, so Python falls back to `a + b` and the
write disappears from the graph: another name or view of `a` then reads the old values, and the traced graph itself
disagrees with the model. The same out-of-place node is recorded here, marked, so that `inplace.out_of_place` can
refuse it exactly when somebody else reads that memory afterwards. A graph the caller traced has no such mark.

A buffer is no Proxy while fx traces, so whatever the model computes from buffers alone (`-self.slopes`,
`float(self.alpha)`, `if self.flag`) is computed once and left in the graph as a constant. `_FrozenValues` notes
those buffers, so that `StreamizeResult.check_baked` can tell when they changed afterwards. A view of a buffer
(`self.table[:, :4]`) shares its memory, follows it, and is not noted.

For the same reason a write into module state from buffers alone (`self.n += 1`, `self.buf.zero_()`) runs once, on
the model's own tensor, and leaves no node: the graph would read the value of the one call the trace made, while the
model writes again on every call. `_FrozenValues` sees the write by the version counter, puts the old values back and
refuses it, as `inplace.out_of_place` refuses a recorded `+=` into module state.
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

from .errors import UnsupportedOpError
from .temporal import same_values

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


def _version(t: torch.Tensor) -> Optional[int]:
    try:
        return t._version
    except RuntimeError:                          # an inference tensor has no version counter
        return None


class _FrozenValues(TorchFunctionMode):
    """While tracing: the model's tensors that an op without any Proxy read values from, or wrote into."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.owner: dict = {}        # storage -> [(qualified name, tensor)]
        self.frozen: dict = {}       # id(tensor) -> (qualified name, tensor)
        self.saved: dict = {}        # id(tensor) -> (tensor, its values before the trace)
        for prefix, m in model.named_modules():
            attrs = [(k, v) for k, v in vars(m).items() if isinstance(v, torch.Tensor)]
            for name, t in [*m.named_parameters(recurse=False), *m.named_buffers(recurse=False), *attrs]:
                s = _storage(t)
                if s is not None:
                    self.owner.setdefault(s, []).append((f"{prefix}.{name}" if prefix else name, t))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        leaves = tree_flatten((args, kwargs))[0]
        if any(isinstance(v, fx.Proxy) for v in leaves):
            return func(*args, **kwargs)          # recorded in the graph
        read = {_storage(v) for v in leaves if isinstance(v, torch.Tensor)} & set(self.owner)
        if not read:
            return func(*args, **kwargs)
        owned = [t for s in read for _, t in self.owner[s]]
        for t in owned:                           # the first touch: an earlier write would have been refused
            self.saved.setdefault(id(t), (t, t.detach().clone()))
        # whatever op writes bumps the counter of the tensor it writes through; `.data` has a counter of its own
        watched = [*owned, *(v for v in leaves if isinstance(v, torch.Tensor) and _storage(v) in read)]
        versions = [_version(t) for t in watched]
        result = func(*args, **kwargs)
        name = getattr(func, "__name__", "")
        written = [t for t, v in zip(watched, versions) if v is not None and _version(t) != v]
        written += [t for t in owned if _version(t) is None and not same_values(t, self.saved[id(t)][1])]
        if written:
            state = self.owner[_storage(written[0])][0][0]
            raise UnsupportedOpError(state, "writes in place into module state (a parameter, buffer or constant) "
                                            f"with `{name}`, from module state alone: tracing runs that once instead "
                                            "of recording it, while the model writes again on every call")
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

    def restore(self) -> None:
        """Give every module tensor the trace touched its values back."""
        for t, values in self.saved.values():
            if not same_values(t, values):        # untouched: no write, so no version bump
                with torch.inference_mode(t.is_inference()), torch.no_grad():
                    if t.shape != values.shape:
                        t.resize_(values.shape)
                    t.copy_(values)


class _Tracer(fx.Tracer):
    def proxy(self, node: fx.Node) -> fx.Proxy:
        return _Proxy(node, self)


def symbolic_trace(model: nn.Module, baked: Optional[list] = None) -> fx.GraphModule:
    """`fx.symbolic_trace(model)`, with the augmented assignments marked.

    `baked` (a list) receives the (qualified name, tensor) pairs of the model whose values the trace froze.
    A write into module state that the trace would run instead of record raises `UnsupportedOpError`, and the model
    keeps its values.
    """
    tracer = _Tracer()
    if not isinstance(model, nn.Module):
        graph = tracer.trace(model)
    else:
        values = _FrozenValues(model)
        try:
            with values:
                graph = tracer.trace(model)
        finally:
            values.restore()
        if baked is not None:
            baked += values.frozen.values()
    return fx.GraphModule(tracer.root, graph, type(model).__name__)
