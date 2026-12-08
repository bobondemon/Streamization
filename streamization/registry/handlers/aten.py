"""ATen ops, as they appear in a torch.export graph (`ep.module()`, pre-dispatch).

An exported node names its op by OpOverload -- `aten.conv1d.default` rather than
`F.conv1d` -- and passes every argument positionally in schema order. For most ops that
order is the Python API's, so the handler that already exists for the Python form is
registered again under every overload of the ATen packet with the same name. What is
genuinely different lives here:

* `aten.slice.Tensor` / `aten.select.int` replace `operator.getitem` on tensors, with
  `INT64_MAX` as the "no end" sentinel;
* conv recipes emit F.conv* rather than the ATen op (list-valued defaults, and the
  separate `.padding` overload for the string forms);
* `constant_pad_nd`, the nearest-exact upsample and `batch_norm` have their own argument
  orders;
* an empty `dim` list means "every dim", so reductions pass through `_dim_op`, which reads
  it that way.

The RNN ops are in `recurrent.py` and the quantization ops in `quant.py`.
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
from torch.fx import Node

from ...errors import AxisTrackingError
from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .helpers import batch_axis_spec, bind_args, const_spec, elementwise_spec, forbidden, layout_spec, length_slice_spec, norm_dim, tensor_rank
from .pointwise import (_batchnorm_fn, _dim_op, _cumsum, _embedding, _index_select, _layernorm_fn, _einsum, _linear, _matmul, _outer, _sdpa,
                        _per_sample_norm, _stack)
from .resample import _convt_fn, upsample_spec
from .shape import _flatten, _size, _view
from .window import _conv_fn, _pad_fn, _pad_spec, _pool_fn, _unfold
from ..tables import P_FALLBACK, P_FORBIDDEN

aten = torch.ops.aten
_INT64_MAX = sys.maxsize


def overloads(packet_name: str, namespace=aten) -> list:
    """Every functional OpOverload of `namespace.<packet_name>`; [] when this torch has no such op.

    The `out=` variants are left out: export functionalises them away, so they never reach us.
    """
    packet = getattr(namespace, packet_name, None)
    if packet is None:
        return []
    return [getattr(packet, o) for o in packet.overloads() if not (o == "out" or o.endswith("_out"))]


# --------------------------------------------------------------------------------------
# name tables: ATen packets whose Python-API handler applies unchanged
# --------------------------------------------------------------------------------------

_UNARY = [
    "relu", "relu6", "sigmoid", "tanh", "gelu", "silu", "elu", "leaky_relu", "softplus", "hardtanh", "hardswish",
    "hardsigmoid", "mish", "selu", "celu", "log_sigmoid", "dropout", "feature_dropout", "alpha_dropout", "abs",
    "exp", "log", "log1p", "log2", "log10", "sqrt", "rsqrt", "neg", "square", "sin", "cos", "clamp", "clip",
    "clamp_min", "clamp_max", "sign", "floor", "ceil", "round", "trunc", "erf", "reciprocal", "nan_to_num",
    "threshold", "logical_not", "isnan", "addcmul", "addcdiv", "lerp", "hardshrink", "softshrink", "masked_fill",
    "clone", "detach", "alias", "contiguous", "to", "_to_copy", "type_as", "zeros_like", "ones_like", "full_like",
    "empty_like", "lift_fresh_copy",
    "_weight_norm", "_weight_norm_interface", "norm_except_dim",     # a torch.export-ed weight_norm: ops on the parameters
]
_BINARY = [
    "add", "sub", "mul", "div", "true_divide", "floor_divide", "rsub", "pow", "maximum", "minimum", "where",
    "fmod", "remainder", "atan2", "hypot", "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or",
    "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
]
_LAYOUT = [
    "transpose", "permute", "unsqueeze", "squeeze", "unflatten", "swapaxes", "swapdims", "movedim",
    "moveaxis", "t", "mT", "mH", "adjoint", "numpy_T", "expand_as", "view_as", "reshape_as", "view_as_real",
    "view_as_complex", "real", "imag", "conj",
]
_VIEW = ["view", "reshape", "_unsafe_view", "expand"]      # sizes that may hold the baked-in time length
_CONST = ["zeros", "ones", "full", "empty", "scalar_tensor", "eye"]
_INPLACE = ["add_", "sub_", "mul_", "div_", "copy_", "fill_", "zero_", "clamp_", "relu_"]
_REDUCE = {                                                 # packet -> position of `dim`
    "sum": 1, "mean": 1, "amax": 1, "amin": 1, "max": 1, "min": 1, "std": 1, "var": 1, "prod": 1,
    "cumprod": 1, "logsumexp": 1, "argmax": 1, "argmin": 1, "softmax": 1, "log_softmax": 1, "_softmax": 1,
    "_log_softmax": 1, "flip": 1, "roll": 2, "norm": 2, "any": 1, "all": 1, "median": 1, "var_mean": 1,
    "std_mean": 1,
}
_FORBIDDEN = {
    "bmm": "bmm mixes batch/time; use matmul with time as a batch dim",
    "baddbmm": "bmm mixes batch/time; use matmul with time as a batch dim",
    "_native_multi_head_attention": "attention over the time axis is not streamable",
    "arange": "arange over a dynamic length",
    "adaptive_avg_pool1d": "adaptive pooling is not streamable", "adaptive_max_pool1d": "adaptive pooling is not streamable",
    "adaptive_avg_pool2d": "adaptive pooling is not streamable", "adaptive_max_pool2d": "adaptive pooling is not streamable",
    "max_pool1d_with_indices": "return_indices=True not supported",
    "max_pool2d_with_indices": "return_indices=True not supported",
    "col2im": "fold/unfold are not supported", "im2col": "fold/unfold are not supported",
    "fft_fft": "fft over time is not streamable", "fft_rfft": "fft over time is not streamable",
    "stft": "stft over time is not supported in v1", "istft": "istft is not supported in v1",
    "gather": "gather/scatter are not supported", "scatter": "gather/scatter are not supported",
    "index": "tensor-valued indexing is not supported",
    "sort": "sort is not supported", "topk": "topk is not supported",
    "repeat": "repeat is not supported", "repeat_interleave": "repeat_interleave is not supported",
    "tile": "tile is not supported", "_local_scalar_dense": "item() is not supported",
    "upsample_linear1d": "interpolate mode 'linear' is not supported in v1 (only nearest / nearest-exact)",
    "upsample_bilinear2d": "interpolate mode 'bilinear' is not supported in v1 (only nearest / nearest-exact)",
    "upsample_bicubic2d": "interpolate mode 'bicubic' is not supported in v1 (only nearest / nearest-exact)",
    "reflection_pad1d": "reflection pad is not supported in v1", "reflection_pad2d": "reflection pad is not supported in v1",
    "replication_pad1d": "replication pad is not supported in v1", "replication_pad2d": "replication pad is not supported in v1",
    "_pad_circular": "circular pad is not streamable",
    "pixel_shuffle": "PixelShuffle not supported", "channel_shuffle": "ChannelShuffle not supported",
    "lstm_cell": "*Cell modules: use nn.LSTM/GRU/RNN", "gru_cell": "*Cell modules: use nn.LSTM/GRU/RNN",
    "rnn_tanh_cell": "*Cell modules: use nn.LSTM/GRU/RNN", "rnn_relu_cell": "*Cell modules: use nn.LSTM/GRU/RNN",
}


# --------------------------------------------------------------------------------------
# handlers with an ATen-specific argument layout
# --------------------------------------------------------------------------------------


def _slice(ctx: NodeCtx) -> TemporalSpec:
    """aten.slice.Tensor(self, dim=0, start=None, end=None, step=1): one dim per node."""
    x = ctx.node.args[0]
    t = ctx.in_time(x)
    if t is None:
        return const_spec(ctx)
    rank = tensor_rank(ctx.in_shape(x))
    b = bind_args(ctx, ["self", "dim", "start", "end", "step"], {"dim": 0, "start": None, "end": None, "step": 1})
    if norm_dim(b["dim"], rank) != t:
        return layout_spec(ctx)
    st, sp, step = b["start"], b["end"], b["step"]
    if isinstance(sp, Node) and st in (None, 0) and step in (None, 1):
        return length_slice_spec(ctx, x, t, sp)
    if any(isinstance(v, Node) for v in (st, sp, step)):
        raise ctx.err("slicing the time axis with a dynamic (data-dependent) bound is not streamable")
    if step not in (None, 1):
        raise ctx.err("strided slicing on the time axis is not supported")
    if sp is not None and sp >= _INT64_MAX:
        sp = None
    out_t = ctx.out_time_dim
    if st in (None, 0) and sp is None:
        if out_t is None:
            raise AxisTrackingError(ctx.name, "time axis lost in slice")
        return TemporalSpec(Kind.LAYOUT, time_dim=t, out_time_dim=out_t)
    if st not in (None, 0) and sp is None:
        if st < 0:
            raise ctx.err("x[..., -c:] (suffix of the time axis) is not streamable")
        return TemporalSpec(Kind.CROP_HEAD, time_dim=t, crop=st, out_time_dim=out_t, extra={"rest_index": None})
    if st in (None, 0) and sp is not None:
        if sp >= 0:
            raise ctx.err("x[..., :c] (fixed-length prefix of the time axis) is not streamable")
        return TemporalSpec(Kind.CROP_TAIL, time_dim=t, crop=-sp, out_time_dim=out_t, extra={"rest_index": None})
    raise ctx.err("slicing the time axis with both start and stop is not supported")


def _select(ctx: NodeCtx) -> TemporalSpec:
    """aten.select.int(self, dim, index): x[..., i] on one dim."""
    x = ctx.node.args[0]
    t = ctx.in_time(x)
    if t is None:
        return const_spec(ctx)
    if norm_dim(ctx.arg(1, "dim"), tensor_rank(ctx.in_shape(x))) == t:
        raise ctx.err("integer indexing on the time axis removes it")
    return layout_spec(ctx)


def _constant_pad_nd(ctx: NodeCtx) -> TemporalSpec:
    """aten.constant_pad_nd(self, pad, value=0) -- F.pad's constant mode, without `mode`."""
    a = ctx.node.args[0]
    t = ctx.in_time(a)
    if t is None:
        return const_spec(ctx)
    b = bind_args(ctx, ["input", "pad", "value"], {"value": 0.0})
    return _pad_spec(ctx, a, t, tuple(b["pad"]), "constant", b["value"])


def _upsample_nearest(mode: str):
    """aten.upsample_nearest{1,2}d.vec(input, output_size, scale_factors)."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        a = ctx.node.args[0]
        t = ctx.in_time(a)
        if t is None:
            return const_spec(ctx)
        b = bind_args(ctx, ["input", "size", "scale_factor"], {"size": None, "scale_factor": None})
        framewise = _framewise_resize(ctx, a, t)
        if framewise is not None:
            return framewise
        if b["scale_factor"] is None:
            raise ctx.err("Upsample/interpolate with explicit size is not streamable; use scale_factor")
        return upsample_spec(ctx, a, t, b["size"], b["scale_factor"], mode, None,
                             {"type": "interpolate_fn", "bound": b})
    return h


def _framewise_resize(ctx: NodeCtx, a, t):
    rank = tensor_rank(ctx.in_shape(a))
    return batch_axis_spec(ctx, t, rank, rank - 2) if rank is not None else None


def _upsample_by_size(ctx: NodeCtx) -> TemporalSpec:
    a = ctx.node.args[0]
    t = ctx.in_time(a)
    if t is None:
        return const_spec(ctx)
    framewise = _framewise_resize(ctx, a, t)       # a size along frequency, on frames folded into the batch
    if framewise is not None:
        return framewise
    raise ctx.err("Upsample/interpolate with explicit size is not streamable; use scale_factor")


def _inplace(ctx: NodeCtx) -> TemporalSpec:
    """In-place ATen ops (`add_`, `copy_`, ...), which export keeps only for side effects on buffers.

    A graph exported in train mode -- as a QAT graph is -- keeps BatchNorm's
    `num_batches_tracked.add_(1)`. It touches no time axis, so it is a CONST op; the
    streaming graph runs it once per call. On a time-bearing tensor it would mutate a
    chunk that other nodes may still read, which the builder does not model.
    """
    if not ctx.time_args():
        return const_spec(ctx)
    raise ctx.err("in-place op on a time-bearing tensor is not supported; export the model in eval mode")


def _prelu(ctx: NodeCtx) -> TemporalSpec:
    """aten.prelu(self, weight): the weight is per channel (dim 1), not right-aligned."""
    return elementwise_spec(ctx, [ctx.node.args[0]])


# --------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------


def install(reg) -> None:
    """Register the ATen forms. The broad sweeps sit at P_FALLBACK, as the Python ones do."""
    def each(names, handler, priority=None):
        for name in names:
            packet = getattr(aten, name, None)      # a graph may call the packet itself: the reference
            ops = overloads(name) + ([packet] if packet is not None else [])   # representation's aten.clamp
            for op in ops:
                if priority is None:
                    reg.function(op, handler)
                else:
                    reg.function(op, handler, priority=priority)

    each(_UNARY + _BINARY, elementwise_spec, P_FALLBACK)
    each(_LAYOUT, layout_spec, P_FALLBACK)
    each(_VIEW, _view)
    each(["flatten"], _flatten)
    each(_CONST, const_spec, P_FALLBACK)
    for name, pos in _REDUCE.items():
        each([name], _dim_op(pos))
    each(["cat", "concat", "concatenate"], _dim_op(1, is_cat=True, default_dim=0))
    each(["stack"], _stack)
    each(["glu"], _dim_op(1, default_dim=-1))
    each(["split", "split_with_sizes", "chunk"], _dim_op(2, default_dim=0))   # a tuple, frame-wise off the time axis
    each(["unbind"], _dim_op(1, default_dim=0))
    each(["diff"], _dim_op(2, default_dim=-1))
    reg.function(aten.max.other, elementwise_spec)      # max(a, b) is binary, not a reduction
    reg.function(aten.min.other, elementwise_spec)
    each(["sym_size"], _size)
    each(["slice"], _slice)
    each(["select"], _select)

    each(["linear"], _linear)
    each(["matmul", "mm"], _matmul)
    each(["einsum"], _einsum)
    each(["scaled_dot_product_attention"], _sdpa)
    each(["layer_norm"], _layernorm_fn)
    each(["cumsum"], _cumsum)
    each(["embedding"], _embedding)
    each(["index_select"], _index_select)
    each(["outer", "ger"], _outer)
    each(["group_norm"], _per_sample_norm("GroupNorm", 2))
    each(["instance_norm"], _per_sample_norm("InstanceNorm", 3))
    each(["batch_norm"], _batchnorm_fn(5))
    each(["prelu"], _prelu)
    each(_INPLACE, _inplace)

    for nd in (1, 2):
        each([f"conv{nd}d"], _conv_fn(nd, fn=F.conv1d if nd == 1 else F.conv2d))
        each([f"conv_transpose{nd}d"], _convt_fn(nd))
        each([f"max_pool{nd}d"], _pool_fn("max", nd))
        each([f"avg_pool{nd}d"], _pool_fn("avg", nd))
        for op, mode in ((getattr(aten, f"upsample_nearest{nd}d", None), "nearest"),
                         (getattr(aten, f"_upsample_nearest_exact{nd}d", None), "nearest-exact")):
            if op is None:
                continue
            reg.function(op.vec, _upsample_nearest(mode))
            reg.function(op.default, _upsample_by_size)
    each(["pad"], _pad_fn)                  # aten.pad(self, pad, mode, value): F.pad's own signature
    each(["constant_pad_nd"], _constant_pad_nd)
    each(["unfold"], _unfold)               # Tensor.unfold(dimension, size, step): the same signature

    for name, why in _FORBIDDEN.items():
        each([name], forbidden(why), P_FORBIDDEN)
