"""Table assembly and the `extract` dispatcher.

The three tables are built once at import from the literal lists in `names` and the handler
families in the sibling modules. MODULE_TABLE is searched in order and is subclass aware, so
forbidden entries go in first and the broad `_UNARY_MODULES` sweep last; register_* calls
insert at the front so a user entry beats both.
"""
from __future__ import annotations

import operator

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import _const, _elementwise, _forbidden, _layout
from .names import (_BINARY_FNS, _BINARY_METHODS, _FORBIDDEN_FNS, _FORBIDDEN_METHODS,
                    _FORBIDDEN_MODULES, _INT_ARITH_FNS, _LAYOUT_FNS, _LAYOUT_METHODS,
                    _REDUCE_FNS, _REDUCE_METHODS, _UNARY_FNS, _UNARY_METHODS,
                    _UNARY_MODULES, _VIEW_METHODS)
from .pointwise import (_batchnorm, _dim_op, _flatten_module, _glu_module, _layernorm_fn,
                        _layernorm_module, _linear, _matmul, _output, _softmax_module)
from .recurrent import _rnn_module
from .resample import _convt_fn, _convt_module, _interpolate_fn, _upsample_module
from .shape import _getattr, _getitem, _int_arith, _size, _view
from .window import _conv_fn, _conv_module, _pad_fn, _pad_module, _pool_fn, _pool_module


FUNCTION_TABLE: dict = {}
METHOD_TABLE: dict = {}
MODULE_TABLE: list = []   # [(type, handler)] searched in order (subclass aware)

for f in _UNARY_FNS + _BINARY_FNS + _INT_ARITH_FNS:
    FUNCTION_TABLE[f] = _int_arith if f in _INT_ARITH_FNS else _elementwise
for f in _LAYOUT_FNS:
    FUNCTION_TABLE[f] = _layout
FUNCTION_TABLE[torch.reshape] = _view
FUNCTION_TABLE[torch.cat] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[torch.concat] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[torch.stack] = _dim_op(1, is_cat=True)
FUNCTION_TABLE[operator.getitem] = _getitem
FUNCTION_TABLE[getattr] = _getattr
FUNCTION_TABLE[torch.matmul] = _matmul
FUNCTION_TABLE[operator.matmul] = _matmul
FUNCTION_TABLE[F.linear] = _linear
FUNCTION_TABLE[F.layer_norm] = _layernorm_fn
FUNCTION_TABLE[F.batch_norm] = _elementwise
FUNCTION_TABLE[F.pad] = _pad_fn
FUNCTION_TABLE[torch.conv1d] = _conv_fn(1)
FUNCTION_TABLE[torch.conv2d] = _conv_fn(2)
FUNCTION_TABLE[F.conv1d] = _conv_fn(1)
FUNCTION_TABLE[F.conv2d] = _conv_fn(2)
FUNCTION_TABLE[torch.conv_transpose1d] = _convt_fn(1)
FUNCTION_TABLE[torch.conv_transpose2d] = _convt_fn(2)
FUNCTION_TABLE[F.conv_transpose1d] = _convt_fn(1)
FUNCTION_TABLE[F.conv_transpose2d] = _convt_fn(2)
FUNCTION_TABLE[F.max_pool1d] = _pool_fn("max", 1)
FUNCTION_TABLE[F.max_pool2d] = _pool_fn("max", 2)
FUNCTION_TABLE[F.avg_pool1d] = _pool_fn("avg", 1)
FUNCTION_TABLE[F.avg_pool2d] = _pool_fn("avg", 2)
FUNCTION_TABLE[F.interpolate] = _interpolate_fn
FUNCTION_TABLE[F.upsample] = _interpolate_fn
for f, pos in _REDUCE_FNS.items():
    FUNCTION_TABLE[f] = _dim_op(pos)
for f, why in _FORBIDDEN_FNS.items():
    FUNCTION_TABLE[f] = _forbidden(why)

for m in _UNARY_METHODS + _BINARY_METHODS:
    METHOD_TABLE[m] = _elementwise
for m in _LAYOUT_METHODS:
    METHOD_TABLE[m] = _layout
for m in _VIEW_METHODS:
    METHOD_TABLE[m] = _view
METHOD_TABLE["size"] = _size
METHOD_TABLE["dim"] = lambda ctx: _const(ctx)
METHOD_TABLE["numel"] = lambda ctx: _const(ctx, dyn_time=ctx.in_time(ctx.node.args[0]) is not None)
METHOD_TABLE["matmul"] = _matmul
METHOD_TABLE["__matmul__"] = _matmul
METHOD_TABLE["__getitem__"] = _getitem
for m, pos in _REDUCE_METHODS.items():
    METHOD_TABLE[m] = _dim_op(pos)
for m, why in _FORBIDDEN_METHODS.items():
    METHOD_TABLE[m] = _forbidden(why)

MODULE_TABLE += [(t, _forbidden(why)) for t, why in _FORBIDDEN_MODULES.items()]
MODULE_TABLE += [
    (nn.Conv1d, _conv_module(1)), (nn.Conv2d, _conv_module(2)),
    (nn.ConvTranspose1d, _convt_module(1)), (nn.ConvTranspose2d, _convt_module(2)),
    (nn.MaxPool1d, _pool_module("max", 1)), (nn.MaxPool2d, _pool_module("max", 2)),
    (nn.AvgPool1d, _pool_module("avg", 1)), (nn.AvgPool2d, _pool_module("avg", 2)),
    (nn.ConstantPad1d, _pad_module), (nn.ConstantPad2d, _pad_module), (nn.ZeroPad1d, _pad_module), (nn.ZeroPad2d, _pad_module),
    (nn.Upsample, _upsample_module),
    (nn.RNNBase, _rnn_module),
    (nn.Linear, _linear), (nn.Bilinear, _forbidden("Bilinear not supported")),
    (nn.modules.batchnorm._BatchNorm, _batchnorm),
    (nn.LayerNorm, _layernorm_module), (nn.Softmax, _softmax_module), (nn.LogSoftmax, _softmax_module),
    (nn.Flatten, _flatten_module), (nn.Unflatten, _flatten_module), (nn.GLU, _glu_module),
    (_UNARY_MODULES, _elementwise),
]


def register_pointwise(target) -> None:
    """Escape hatch: declare a function / method name / module type as pointwise along time."""
    if isinstance(target, str):
        METHOD_TABLE[target] = _elementwise
    elif isinstance(target, type) and issubclass(target, nn.Module):
        MODULE_TABLE.insert(0, (target, _elementwise))
    else:
        FUNCTION_TABLE[target] = _elementwise


def register_handler(target, handler) -> None:
    if isinstance(target, str):
        METHOD_TABLE[target] = handler
    elif isinstance(target, type) and issubclass(target, nn.Module):
        MODULE_TABLE.insert(0, (target, handler))
    else:
        FUNCTION_TABLE[target] = handler


def _lookup_module(m: nn.Module):
    for typ, h in MODULE_TABLE:
        if isinstance(m, typ):
            return h
    return None


def extract(ctx: NodeCtx) -> TemporalSpec:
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
        h = _lookup_module(m)
        if h is None:
            # leaf module with no parameters and identical in/out shape is NOT assumed pointwise
            raise ctx.err(f"unknown module type {type(m).__name__}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_function":
        h = FUNCTION_TABLE.get(n.target)
        if h is None:
            raise ctx.err(f"unknown function {getattr(n.target, '__name__', n.target)}; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    if n.op == "call_method":
        h = METHOD_TABLE.get(n.target)
        if h is None:
            raise ctx.err(f"unknown method '{n.target}'; use register_pointwise() if it is pointwise along time")
        return h(ctx)
    raise ctx.err(f"unknown op {n.op}")
