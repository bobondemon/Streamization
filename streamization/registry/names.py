"""The literal op name / type tables. Data only -- no imports from siblings."""
from __future__ import annotations

import operator

import torch
import torch.nn as nn
import torch.nn.functional as F


_UNARY_FNS = [
    torch.relu, F.relu, torch.relu_, F.relu6, torch.sigmoid, F.sigmoid, torch.tanh, F.tanh, F.gelu, F.silu,
    F.elu, F.leaky_relu, F.softplus, F.hardtanh, F.hardswish, F.hardsigmoid, F.mish, F.selu, F.celu, F.logsigmoid,
    F.dropout, torch.dropout, torch.abs, torch.exp, torch.log, torch.log1p, torch.sqrt, torch.rsqrt, torch.neg,
    torch.square, torch.sin, torch.cos, torch.clamp, torch.clip, torch.sign, torch.floor, torch.ceil, torch.round,
    torch.erf, torch.pow, torch.sigmoid_, torch.tanh_, torch.clone, torch.detach, torch.nan_to_num, torch.threshold,
    F.threshold, torch.logical_not, torch.isnan, F.prelu, torch.addcmul, torch.lerp,
]
_INT_ARITH_FNS = [operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv, operator.pow,
                  operator.neg, operator.mod]   # also shape arithmetic on python ints -> _int_arith (keeps dyn_time)
_BINARY_FNS = [
    operator.and_, operator.or_, operator.xor, operator.lt, operator.le, operator.gt, operator.ge, operator.eq,
    operator.ne, operator.invert, operator.abs, torch.add, torch.sub, torch.mul, torch.div, torch.true_divide,
    torch.maximum, torch.minimum, torch.where, torch.fmod, torch.remainder, torch.atan2, torch.eq, torch.ne, torch.lt,
    torch.le, torch.gt, torch.ge, torch.logical_and, torch.logical_or, torch.rsub, torch.hypot, torch.complex, torch.polar,
]
_LAYOUT_FNS = [torch.transpose, torch.permute, torch.reshape, torch.unsqueeze, torch.squeeze, torch.flatten,
               torch.swapaxes, torch.swapdims, torch.movedim, torch.moveaxis, torch.t, torch.view_as_real,
               torch.view_as_complex, torch.real, torch.imag, torch.conj, torch.contiguous_format]
_UNARY_METHODS = ["relu", "sigmoid", "tanh", "abs", "exp", "log", "sqrt", "neg", "clamp", "clip", "float", "double",
                  "half", "int", "long", "bool", "to", "type", "type_as", "contiguous", "clone", "detach", "pow",
                  "square", "sin", "cos", "exp_", "relu_", "sigmoid_", "tanh_", "clamp_", "mul_", "add_", "sub_",
                  "div_", "fill_", "zero_", "neg_", "abs_", "sign", "floor", "ceil", "round", "log1p", "rsqrt",
                  "erf", "nan_to_num", "masked_fill", "lerp", "addcmul", "new_tensor"]
_BINARY_METHODS = ["add", "sub", "mul", "div", "true_divide", "rsub", "maximum", "minimum", "where", "eq", "ne",
                   "lt", "le", "gt", "ge", "fmod", "remainder", "__add__", "__sub__", "__mul__", "__truediv__",
                   "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "logical_and", "logical_or", "atan2"]
_LAYOUT_METHODS = ["transpose", "permute", "unsqueeze", "squeeze", "flatten", "t", "swapaxes", "swapdims",
                   "movedim", "moveaxis", "expand", "expand_as", "unflatten", "real", "imag", "conj", "view_as",
                   "reshape_as", "as_strided"]
_VIEW_METHODS = ["view", "reshape"]

_UNARY_MODULES = (nn.ReLU, nn.ReLU6, nn.GELU, nn.SiLU, nn.Tanh, nn.Sigmoid, nn.ELU, nn.LeakyReLU, nn.PReLU,
                  nn.Softplus, nn.Hardtanh, nn.Hardswish, nn.Hardsigmoid, nn.Mish, nn.SELU, nn.CELU, nn.LogSigmoid,
                  nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout, nn.Identity, nn.Threshold, nn.Tanhshrink,
                  nn.Softsign, nn.Hardshrink, nn.Softshrink)

_REDUCE_FNS = {
    torch.sum: 1, torch.mean: 1, torch.amax: 1, torch.amin: 1, torch.max: 1, torch.min: 1, torch.std: 1,
    torch.var: 1, torch.prod: 1, torch.cumsum: 1, torch.cumprod: 1, torch.logsumexp: 1, torch.argmax: 1,
    torch.argmin: 1, torch.softmax: 1, torch.log_softmax: 1, F.softmax: 1, F.log_softmax: 1, F.softmin: 1,
    F.glu: 1, torch.flip: 1, torch.roll: 2, F.normalize: 2, torch.norm: 2, torch.nn.functional.gumbel_softmax: 2,
    torch.any: 1, torch.all: 1, torch.median: 1, torch.var_mean: 1, torch.std_mean: 1, torch.diff: 2,
}
_REDUCE_METHODS = {
    "sum": 1, "mean": 1, "amax": 1, "amin": 1, "max": 1, "min": 1, "std": 1, "var": 1, "prod": 1, "cumsum": 1,
    "cumprod": 1, "logsumexp": 1, "argmax": 1, "argmin": 1, "softmax": 1, "log_softmax": 1, "flip": 1,
    "roll": 2, "norm": 2, "any": 1, "all": 1, "median": 1, "diff": 2,
}
_FORBIDDEN_FNS = {
    torch.einsum: "einsum is not supported in v1",
    torch.bmm: "bmm mixes batch/time; use matmul with time as a batch dim",
    F.scaled_dot_product_attention: "attention over the time axis is not streamable",
    F.multi_head_attention_forward: "attention over the time axis is not streamable",
    torch.split: "split/chunk/unbind are not supported in v1", torch.chunk: "split/chunk/unbind are not supported in v1",
    torch.unbind: "split/chunk/unbind are not supported in v1", torch.arange: "arange over a dynamic length",
    F.group_norm: "GroupNorm normalises over time", F.instance_norm: "InstanceNorm normalises over time",
    F.adaptive_avg_pool1d: "adaptive pooling is not streamable", F.adaptive_max_pool1d: "adaptive pooling is not streamable",
    F.adaptive_avg_pool2d: "adaptive pooling is not streamable", F.adaptive_max_pool2d: "adaptive pooling is not streamable",
    F.fold: "fold/unfold are not supported", F.unfold: "fold/unfold are not supported",
    torch.fft.fft: "fft over time is not streamable", torch.stft: "stft over time is not streamable",
    torch.istft: "istft is not streamable", torch.gather: "gather/scatter are not supported",
    torch.index_select: "index_select is not supported", torch.sort: "sort is not supported", torch.topk: "topk is not supported",
}
_FORBIDDEN_METHODS = {"split": "split/chunk/unbind are not supported in v1", "chunk": "split/chunk/unbind are not supported in v1",
                      "unbind": "split/chunk/unbind are not supported in v1", "unfold": "unfold is not supported",
                      "sort": "sort is not supported", "topk": "topk is not supported", "gather": "gather is not supported",
                      "index_select": "index_select is not supported", "repeat": "repeat is not supported",
                      "repeat_interleave": "repeat_interleave is not supported", "tile": "tile is not supported",
                      "item": "item() is not supported", "tolist": "tolist() is not supported", "numpy": "numpy() is not supported"}
_FORBIDDEN_MODULES = {
    nn.GroupNorm: "GroupNorm normalises over time", nn.InstanceNorm1d: "InstanceNorm normalises over time",
    nn.InstanceNorm2d: "InstanceNorm normalises over time", nn.LocalResponseNorm: "LocalResponseNorm not supported",
    nn.MultiheadAttention: "attention over the time axis is not streamable",
    nn.TransformerEncoderLayer: "attention over the time axis is not streamable",
    nn.TransformerEncoder: "attention over the time axis is not streamable",
    nn.AdaptiveAvgPool1d: "adaptive pooling is not streamable", nn.AdaptiveAvgPool2d: "adaptive pooling is not streamable",
    nn.AdaptiveMaxPool1d: "adaptive pooling is not streamable", nn.AdaptiveMaxPool2d: "adaptive pooling is not streamable",
    nn.Unfold: "unfold is not supported", nn.Fold: "fold is not supported",
    nn.ReflectionPad1d: "reflection pad", nn.ReflectionPad2d: "reflection pad",
    nn.ReplicationPad1d: "replication pad", nn.ReplicationPad2d: "replication pad",
    nn.CircularPad1d: "circular pad", nn.CircularPad2d: "circular pad",
    nn.PixelShuffle: "PixelShuffle not supported", nn.ChannelShuffle: "ChannelShuffle not supported",
    nn.Embedding: "Embedding not supported", nn.LSTMCell: "*Cell modules: use nn.LSTM/GRU/RNN",
    nn.GRUCell: "*Cell modules: use nn.LSTM/GRU/RNN", nn.RNNCell: "*Cell modules: use nn.LSTM/GRU/RNN",
}
