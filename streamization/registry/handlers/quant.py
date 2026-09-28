"""Quantization ops and observers, as PT2E leaves them in a graph.

After `convert_pt2e` a static-quantized graph is plain ATen plus quantize / dequantize
pairs whose scale and zero point are constants, so every one of them is pointwise along
time -- including the per-channel forms, provided the channel axis is not time.

What is *not* pointwise is anything that derives its scale from the data:

* dynamic per-tensor quantization (`choose_qparams.tensor`) takes a min/max over the
  whole tensor, time included, so a chunk would be quantized with its own scale;
* per-token quantization reduces over the last dim only, so it is pointwise exactly when
  time is not the last dim.

The prepared graph (`prepare_pt2e`, calibration stage) holds observer modules instead. An
observer's forward is the identity; what matters is whether the statistic it records is
the same when the sequence arrives in chunks. A running min/max is (min and max are
associative, and an empty chunk is skipped), so streaming calibration yields exactly the
offline qparams. A moving average or a histogram depends on how the sequence was cut, and
a FakeQuantize that is still observing quantizes each chunk with the scale seen so far --
those are rejected. Statistics over a bounded window of frames would be a WINDOW op in
their own right; that is on the roadmap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch.fx import Node

from ...temporal import Kind, TemporalSpec
from .context import NodeCtx
from .aten import overloads
from .helpers import const_spec, elementwise_spec, norm_dim, single_time_input, tensor_rank

try:                                        # registers torch.ops.quantized_decomposed
    from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib  # noqa: F401
except Exception:                           # pragma: no cover - torch without it
    pass

_QD = getattr(torch.ops, "quantized_decomposed", None)


def _ops(namespace, name: str) -> list:
    return [] if namespace is None else overloads(name, namespace)


def _input(ctx: NodeCtx):
    """(x, t) for the tensor being (de)quantized, which is always argument 0."""
    x = ctx.node.args[0]
    return x, ctx.in_time(x)


def _time_tensors(ctx: NodeCtx, x) -> list:
    """x plus any qparam tensor that itself carries time (per-token scales)."""
    return [x] + [a for a, _ in ctx.time_args() if a is not x]


def _per_tensor(ctx: NodeCtx) -> TemporalSpec:
    x, t = _input(ctx)
    if t is None:
        return const_spec(ctx)
    return elementwise_spec(ctx, _time_tensors(ctx, x))


def _per_channel(axis_pos: int):
    def h(ctx: NodeCtx) -> TemporalSpec:
        x, t = _input(ctx)
        if t is None:
            return const_spec(ctx)
        axis = ctx.arg(axis_pos, "axis")
        if norm_dim(axis, tensor_rank(ctx.in_shape(x))) == t:
            raise ctx.err("per-channel quantization along the time axis: one scale per frame is not a fixed parameter")
        return elementwise_spec(ctx, [x])
    return h


def _per_token(ctx: NodeCtx) -> TemporalSpec:
    """quantize / dequantize / choose_qparams per token: statistics over the last dim."""
    x, t = _input(ctx)
    if t is None:
        return const_spec(ctx)
    if t == tensor_rank(ctx.in_shape(x)) - 1:
        raise ctx.err("per-token quantization reduces over the last dim, which is the time axis")
    if isinstance(ctx.runs.time_dim, tuple):     # choose_qparams_per_token -> (scales, zero_points)
        spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t)
        spec.extra["outputs"] = list(ctx.runs.time_dim)
        return spec
    return elementwise_spec(ctx, _time_tensors(ctx, x))


def _dynamic_per_tensor(ctx: NodeCtx) -> TemporalSpec:
    x, t = _input(ctx)
    if t is None:
        return const_spec(ctx)
    raise ctx.err("dynamic per-tensor quantization takes its scale from the whole sequence (time included); "
                  "use static quantization or per-token dynamic quantization")


def _group(ctx: NodeCtx) -> TemporalSpec:
    x, t = _input(ctx)
    if t is None:
        return const_spec(ctx)
    raise ctx.err("group-wise quantization is only supported on weights")


def _affine(block_pos: int):
    """torchao quantize_affine / dequantize_affine / choose_qparams_affine: one block per `block_size`."""
    def h(ctx: NodeCtx) -> TemporalSpec:
        x, t = _input(ctx)
        if t is None:
            return const_spec(ctx)
        block = ctx.arg(block_pos, "block_size")
        if not isinstance(block, (tuple, list)) or len(block) <= t or block[t] != 1:
            raise ctx.err("affine quantization blocks span the time axis (block_size along time must be 1)")
        if isinstance(ctx.runs.time_dim, tuple):
            spec = TemporalSpec(Kind.POINTWISE, time_dim=t, out_time_dim=t)
            spec.extra["outputs"] = list(ctx.runs.time_dim)
            return spec
        return elementwise_spec(ctx, _time_tensors(ctx, x))
    return h


# --------------------------------------------------------------------------------------
# integer state: a dequantize is a frame-local decoder
# --------------------------------------------------------------------------------------


@dataclass
class Decoder:
    """A `dequantize` whose input can be buffered instead of its output.

    dequantize with constant qparams is elementwise, so dq(cat(a, b)) == cat(dq(a), dq(b))
    bit for bit: a FIFO / delay line may hold the integer frames and decode them after the
    concat. The analysis asks `decoder_of` for the source of every buffered input; the
    builder then buffers `q` and re-emits the dequantize (`node`) on the buffer.
    """
    node: Node                 # the dequantize
    q: Node                    # its integer input, which the state holds instead
    dtype: torch.dtype         # of q
    zero_point: int
    quant_min: int
    quant_max: int
    _args: tuple               # the dequantize's arguments after the input, constants resolved
    _kwargs: dict
    _probe_shape: tuple        # 1 element, or one per channel for per-channel

    def decode(self, q: int) -> torch.Tensor:
        x = torch.full(self._probe_shape, q, dtype=self.dtype)
        return self.node.target(x, *self._args, **self._kwargs)

    def encode(self, v: float) -> Optional[int]:
        """The integer whose decoding is exactly `v` (a padding value), or None.

        -inf (MaxPool's padding) has no integer form, but quant_min decodes to a value no
        larger than any real frame, and PyTorch keeps pad <= k/2, so every window still
        holds a real frame and the max is unchanged.
        """
        if v == float("-inf"):
            return self.quant_min
        cands = [self.zero_point] if v == 0 else sorted({self.zero_point + round(v / float(s)) for s in
                                                         self._scales() if float(s) != 0.0})
        for q in cands:
            if self.quant_min <= q <= self.quant_max and bool((self.decode(q) == v).all()):
                return q
        return None

    def _scales(self) -> list:
        s = self._args[0]
        return s.flatten().tolist() if isinstance(s, torch.Tensor) else [s]


_DQ_PER_TENSOR = _ops(_QD, "dequantize_per_tensor")
_DQ_PER_CHANNEL = _ops(_QD, "dequantize_per_channel")


def decoder_of(src: Node, infos: dict, gm) -> Optional[Decoder]:
    """A Decoder if `src` is a dequantize whose integer input carries the same frames."""
    if src.op != "call_function" or src.target not in (*_DQ_PER_TENSOR, *_DQ_PER_CHANNEL):
        return None
    q = src.args[0]
    if not isinstance(q, Node):
        return None
    iq, isrc = infos[q.name], infos[src.name]
    if iq.spec is None or iq.S is None or iq.spec.out_time_dim != isrc.spec.out_time_dim or iq.shape != isrc.shape:
        return None
    if not isinstance(iq.dtype, torch.dtype) or iq.dtype.is_floating_point:
        return None

    def const(a):
        if not isinstance(a, Node):
            return a
        if a.op != "get_attr":
            raise LookupError
        obj = gm
        for part in a.target.split("."):
            obj = getattr(obj, part)
        return obj.detach()

    try:
        args = tuple(const(a) for a in src.args[1:])
        kwargs = {k: const(v) for k, v in src.kwargs.items()}
    except LookupError:                     # a computed qparam: not a constant we can reason about
        return None
    names = [a.name for a in src.target._schema.arguments[1:]]
    bound = dict(zip(names, args), **kwargs)
    zp = bound.get("zero_point", bound.get("zero_points"))
    rank = len(isrc.shape)
    if src.target in _DQ_PER_CHANNEL:
        if zp is None or not isinstance(zp, torch.Tensor) or zp.numel() == 0 or not bool((zp == zp.flatten()[0]).all()):
            return None                     # one padding integer must decode to the same value in every channel
        zp = zp.flatten()[0]
        shape = [1] * rank
        shape[bound["axis"] % rank] = bound["scales"].numel()
        probe = tuple(shape)
    else:
        probe = (1,)
    as_int = lambda v: int(v.item()) if isinstance(v, torch.Tensor) else int(v)
    return Decoder(node=src, q=q, dtype=iq.dtype, zero_point=as_int(zp), quant_min=as_int(bound["quant_min"]),
                   quant_max=as_int(bound["quant_max"]), _args=args, _kwargs=kwargs, _probe_shape=probe)


# --------------------------------------------------------------------------------------
# observers / fake-quant modules (prepare_pt2e, prepare_qat_pt2e)
# --------------------------------------------------------------------------------------

# identity forward and a statistic that does not depend on how the sequence is chunked
_CHUNK_INVARIANT = {"MinMaxObserver", "PerChannelMinMaxObserver", "PlaceholderObserver", "NoopObserver",
                    "FixedQParamsObserver", "ReuseInputObserver"}
_WHY = {
    "MovingAverageMinMaxObserver": "a moving-average observer weights each call equally, so its statistic depends on the chunking",
    "MovingAveragePerChannelMinMaxObserver": "a moving-average observer weights each call equally, so its statistic depends on the chunking",
    "HistogramObserver": "a histogram observer re-bins as its range grows, so its statistic depends on the chunking",
    "RecordingObserver": "a recording observer stores each call's tensor, so its record depends on the chunking",
}


def _observer(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    name = type(m).__name__
    if name in _CHUNK_INVARIANT:
        axis = getattr(m, "ch_axis", None)
        if axis is not None and name.startswith("PerChannel") and norm_dim(axis, tensor_rank(ctx.in_shape(a))) == t:
            raise ctx.err("per-channel observer along the time axis")
        return elementwise_spec(ctx, [a])
    raise ctx.err(_WHY.get(name, f"observer {name} is not known to be chunk-invariant") +
                  "; calibrate offline, or streamize the convert_pt2e graph")


def _fake_quant(ctx: NodeCtx) -> TemporalSpec:
    a, t = single_time_input(ctx)
    if a is None:
        return const_spec(ctx)
    m = ctx.module
    observing = bool(getattr(m, "observer_enabled", torch.tensor([0]))[0])
    if observing and type(m).__name__ != "FixedQParamsFakeQuantize":
        raise ctx.err("FakeQuantize with its observer enabled quantizes each chunk with the scale seen so far; "
                      "disable the observer (or convert_pt2e) before streamizing")
    return elementwise_spec(ctx, [a])


class _MatchByName(type):
    """isinstance() by base-class name, so torchao's classes match without importing torchao.

    torch.ao and torchao each define their own ObserverBase / FakeQuantizeBase (torchao's
    are copies, not subclasses), and importing torchao costs most of a second -- too much
    for every `import streamization`.
    """
    def __instancecheck__(cls, obj) -> bool:
        return any(c.__name__ in cls.base_names and c.__module__.startswith(cls.packages)
                   for c in type(obj).__mro__)


class QuantObserver(metaclass=_MatchByName):
    """Matches any torch.ao / torchao observer module."""
    base_names = frozenset({"ObserverBase", "AffineQuantizedObserverBase"})
    packages = ("torch.ao.quantization", "torchao.quantization")


class QuantFakeQuantize(metaclass=_MatchByName):
    """Matches any torch.ao / torchao FakeQuantize module."""
    base_names = frozenset({"FakeQuantizeBase"})
    packages = ("torch.ao.quantization", "torchao.quantization")


def install(reg) -> None:
    """Register quantized_decomposed / torchao ops and the observer modules."""
    def each(namespace, names, handler):
        for name in names:
            for op in _ops(namespace, name):
                reg.function(op, handler)

    each(_QD, ["quantize_per_tensor", "dequantize_per_tensor", "convert_element_type"], _per_tensor)
    each(_QD, ["quantize_per_channel", "dequantize_per_channel", "fake_quant_per_channel"], _per_channel(3))
    each(_QD, ["quantize_per_token", "dequantize_per_token", "choose_qparams_per_token",
               "choose_qparams_per_token_asymmetric", "_choose_qparams_per_token_asymmetric_impl"], _per_token)
    each(_QD, ["choose_qparams", "choose_qparams_symmetric"], _dynamic_per_tensor)
    each(_QD, ["quantize_per_channel_group", "dequantize_per_channel_group"], _group)

    tao = getattr(torch.ops, "torchao", None)
    each(tao, ["quantize_affine", "dequantize_affine"], _affine(1))
    each(tao, ["choose_qparams_affine"], _affine(2))

    reg.module(QuantFakeQuantize, _fake_quant)
    reg.module(QuantObserver, _observer)
