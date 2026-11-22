"""Fused attention over time with a banded `attn_mask`, rewritten into `window_attention`.

`F.scaled_dot_product_attention(q, k, v, attn_mask=m)` over time is refused by its handler: a frame attends to
other frames' keys, and nothing about the fused op says how many. But the mask usually does. When `m` is built
from the sequence length alone (`arange`, comparisons, a slice of a max-length buffer, ...) it is a function of
T, and a sliding-window or relative-position mask is a *Toeplitz band*: entry (i, j) depends only on j - i, and
only offsets -past .. future are not -inf. Such an op is exactly `window_attention(q, k, v, past, future, bias)`
with `bias[d]` the mask's value at offset d, which the tool streams with a bounded state.

What cannot be read off the graph is checked on the values: the mask sub-graph is evaluated alone at several
lengths, and must be the same band at every one of them (cropped to T x T), with offset 0 attended so no row is
ever fully masked. The band is located at a length well beyond its width, so an unbounded mask (plain causal)
is refused rather than mistaken for a wide window. This is a probe, like the time-axis analysis itself: a mask
that only changes shape past the largest probed length would escape it. A mask written in place by an op outside
its own computation is not trusted, since evaluating the computation alone would not see the write.

A mask that is (T, T) at every length but not such a band is refused here, naming the SDPA node and why. Any
other SDPA with a mask is left alone, with the reason stored on the node for the handler's error message.
"""
from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx import Node

from .errors import UnsupportedOpError
from .ops.attention import window_attention

_SDPA_TARGETS = (F.scaled_dot_product_attention, torch.ops.aten.scaled_dot_product_attention.default,
                 torch.ops.aten.scaled_dot_product_attention)
_ARGS = ["query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"]
_DEFAULTS = {"attn_mask": None, "dropout_p": 0.0, "is_causal": False, "scale": None, "enable_gqa": False}
_SHAPE_ATTRS = {"shape", "device", "dtype", "ndim"}
_SHAPE_METHODS = {"size", "dim"}
_SHAPE_FNS = {torch.ops.aten.sym_size.int, torch.ops.aten.sym_size, torch.ops.aten.sym_numel.default,
              torch.ops.aten.dim.default}
_MAX_ELEMENTS = 1 << 23       # the largest probed mask, after collapsing broadcast dims (~2900 x 2900 for one head)
REJECTED = "sdpa_band_rejected"


def _bind(n: Node) -> dict:
    out = dict(_DEFAULTS)
    for i, name in enumerate(_ARGS):
        if i < len(n.args):
            out[name] = n.args[i]
        elif name in n.kwargs:
            out[name] = n.kwargs[name]
    return out


def _reads_shape_only(n: Node) -> bool:
    """`n` uses its input's shape / dtype / device, never its values."""
    if n.op == "call_function" and n.target is getattr:
        return n.args[1] in _SHAPE_ATTRS
    if n.op == "call_method":
        return n.target in _SHAPE_METHODS
    return n.op == "call_function" and n.target in _SHAPE_FNS


def _ancestors(mask: Node) -> Optional[set]:
    """The nodes needed to compute `mask`, or None if its value depends on an input's values.

    Below a shape read (`y.shape`, `aten.sym_size`) the nodes are still needed, to produce `y`, but whatever they
    compute only reaches the mask through `y`'s shape, so meeting an input there is not a value dependence.
    """
    seen, stack = {}, [(mask, False)]
    while stack:
        n, shape_only = stack.pop()
        if n in seen and (not seen[n] or shape_only):
            continue                                     # already visited at least as strictly
        seen[n] = shape_only
        if n.op == "placeholder" and not shape_only:
            return None
        below = shape_only or _reads_shape_only(n)
        stack += [(a, below) for a in n.all_input_nodes]
    return set(seen)


def _value_sources(gm: fx.GraphModule, mask: Node) -> list:
    """The model's tensors whose values the mask depends on (not those it only needs a shape of, e.g. a front end)."""
    out, seen, stack = [], set(), [mask]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "get_attr":
            obj = gm
            for part in n.target.split("."):
                obj = getattr(obj, part)
            out += [obj] if isinstance(obj, torch.Tensor) else []
        elif n.op == "call_module":
            m = gm.get_submodule(n.target)
            out += [*m.parameters(), *m.buffers()]
        if not _reads_shape_only(n):
            stack += n.all_input_nodes
    return out


def _mask_function(gm: fx.GraphModule, mask: Node, nodes: set):
    """A GraphModule computing `mask` from the model's inputs, through their shapes alone."""
    g, env = fx.Graph(), {}
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            env[n] = g.node_copy(n)
        elif n in nodes:
            env[n] = g.node_copy(n, env.__getitem__)
    g.output(env[mask])
    return fx.GraphModule(gm, g)


def _inputs_of_length(example_input, time_dim: int, T: int) -> tuple:
    args = tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    x = args[0]
    shape = list(x.shape)
    shape[time_dim % x.dim()] = T
    return (torch.zeros(shape, dtype=x.dtype, device=x.device),) + args[1:]


def _additive(m: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    for d in range(m.dim() - 2):                         # an `expand`ed dim holds one slice: keep just that
        if m.stride(d) == 0:
            m = m.narrow(d, 0, 1)
    if m.dtype == torch.bool:
        return torch.zeros(m.shape, dtype=dtype, device=m.device).masked_fill(~m, float("-inf"))
    return m


def _band_of(b: torch.Tensor):
    """(past, future, per-offset values (..., width)) of an additive (..., T, T) mask, or a reason it is no band."""
    T = b.shape[-1]
    per = {}
    for d in range(-(T - 1), T):
        diag = torch.diagonal(b, offset=d, dim1=-2, dim2=-1)               # (..., T - |d|)
        first = diag[..., :1]
        if not torch.equal(diag, first.expand_as(diag)):
            return f"attn_mask is not a band: its value at offset j - i = {d} varies along the diagonal"
        per[d] = first[..., 0]
    live = [d for d, v in per.items() if bool((v != float("-inf")).any())]
    if not live:
        return "attn_mask masks every key"
    past, future = -min(live), max(live)
    if not bool((per[0] != float("-inf")).all()):
        return "attn_mask does not let a frame attend to itself, so the first / last frames may have nothing to attend to"
    return past, future, torch.stack([per[d] for d in range(-past, future + 1)], -1)


def _expected(bias: torch.Tensor, past: int, future: int, T: int) -> torch.Tensor:
    i = torch.arange(T, device=bias.device)
    off = i[None, :] - i[:, None]                                            # j - i
    idx = (off + past).clamp(0, past + future)
    full = bias[..., idx]                                                    # (..., T, T)
    return full.masked_fill((off < -past) | (off > future), float("-inf"))


def _squeeze_broadcast(bias: torch.Tensor) -> torch.Tensor:
    """Collapse a leading dim to size 1 where every slice is the same (a batch dim the mask was expanded over)."""
    for d in range(bias.dim() - 1):
        if bias.shape[d] > 1 and torch.equal(bias, bias.narrow(d, 0, 1).expand_as(bias)):
            bias = bias.narrow(d, 0, 1)
    return bias


def find_band(mask_fn, example_len: int, dtype: torch.dtype):
    """(past, future, bias) if mask_fn(T) is one bounded Toeplitz band at every probed T, else a reason (str)."""
    def at(T):
        m = mask_fn(T)
        if not isinstance(m, torch.Tensor) or m.dim() < 2 or tuple(m.shape[-2:]) != (T, T):
            return None
        return _additive(m, dtype)

    T = max(64, 2 * example_len)
    while True:
        b = at(T)
        if b is None:
            return None                                  # not a (T, T) mask over the time axis: not ours
        band = _band_of(b)
        if isinstance(band, str):
            return band
        past, future, bias = band
        if 4 * max(past, future) < T:
            break
        if 4 * b.numel() > _MAX_ELEMENTS:
            return (f"attn_mask is not a bounded band: it reaches {max(past, future)} frames at length {T} "
                    "(plain causal attention keeps an unbounded cache)")
        T *= 2
    width = past + future + 1
    for t in sorted({1, 2, 3, width, width + 1, example_len, T // 2 + 1}):
        try:
            got = at(t)
        except Exception:                                # a length the mask sub-graph cannot build: not probed
            continue
        if got is None or not torch.equal(got, _expected(bias, past, future, t)):
            return f"attn_mask is not the same band at length {t} as at length {T}"
    return past, future, _squeeze_broadcast(bias)


class _Window(nn.Module):
    """The traced template spliced in for one SDPA node."""

    def __init__(self, past: int, future: int, scale):
        super().__init__()
        self.past, self.future, self.scale = past, future, scale

    def forward(self, q, k, v, bias):
        return window_attention(q, k, v, self.past, self.future, bias=bias, scale=self.scale)


def _splice(gm: fx.GraphModule, n: Node, a: dict, past: int, future: int, bias: torch.Tensor) -> None:
    template = fx.symbolic_trace(_Window(past, future, a["scale"]))
    name = f"_{n.name}_band_bias"
    gm.register_buffer(name, bias)
    with gm.graph.inserting_before(n):
        b = gm.graph.get_attr(name)
        phs = [p for p in template.graph.nodes if p.op == "placeholder"]
        val_map = dict(zip(phs, (a["query"], a["key"], a["value"], b)))
        out = gm.graph.graph_copy(template.graph, val_map)
    n.replace_all_uses_with(out)
    gm.graph.erase_node(n)


def _writes_in_place(n: Node) -> bool:
    if n.op == "call_method":
        return n.target.endswith("_")
    schema = getattr(n.target, "_schema", None) if n.op == "call_function" else None
    return schema is not None and schema.is_mutable


_VIEW_NAMES = {"view", "reshape", "transpose", "permute", "unsqueeze", "squeeze", "expand", "expand_as", "view_as",
               "reshape_as", "flatten", "unflatten", "narrow", "select", "slice", "t", "contiguous", "as_strided",
               "movedim", "swapaxes", "alias", "detach", "getitem", "__getitem__", "_unsafe_view"}


def _may_alias_input(n: Node) -> bool:
    """`n` may return a view of its first input (conservative: by op name for the Python forms)."""
    if n.op == "call_method":
        return n.target in _VIEW_NAMES
    if n.op != "call_function":
        return False
    schema = getattr(n.target, "_schema", None)
    if schema is not None:
        return any(r.alias_info is not None for r in schema.returns)
    return getattr(n.target, "__name__", "") in _VIEW_NAMES


def _written_from_outside(gm: fx.GraphModule, nodes: set) -> bool:
    """Some op outside the mask sub-graph writes in place into one of its tensors, or into a view of one.

    The sub-graph only holds the mask's ancestors, so such a write (`buf.masked_fill_(...)` as a statement) would
    be missed when the mask is evaluated alone.
    """
    for w in gm.graph.nodes:
        if w in nodes or not _writes_in_place(w) or not w.args or not isinstance(w.args[0], Node):
            continue
        n = w.args[0]
        while True:
            if n in nodes:
                return True
            if not _may_alias_input(n) or not n.args or not isinstance(n.args[0], Node):
                break
            n = n.args[0]
    return False


def _erase_unused(gm: fx.GraphModule, nodes: set) -> None:
    """Erase what is left of a replaced mask's sub-graph.

    eliminate_dead_code keeps in-place ops (MultiheadAttention builds its float mask with `masked_fill_`), and
    with them the mask's `arange`, which the analysis would refuse. An in-place op is erased only when the
    tensor it writes is itself used by nothing but the mask sub-graph.
    """
    for n in reversed(list(gm.graph.nodes)):
        if n not in nodes or n.users or n.op in ("placeholder", "get_attr", "output"):
            continue
        if _writes_in_place(n):
            written = n.args[0]
            if not isinstance(written, Node) or any(u is not n and u not in nodes for u in written.users):
                continue
        gm.graph.erase_node(n)


def banded_sdpa_as_window(gm: fx.GraphModule, example_input, time_dim: int,
                          baked: Optional[list] = None) -> fx.GraphModule:
    """Rewrite every SDPA whose `attn_mask` is a bounded band over time into `window_attention`.

    Returns `gm` itself when there is no SDPA with a computed mask; otherwise a new GraphModule sharing `gm`'s
    parameters (`gm` is left untouched). Raises UnsupportedOpError for a (T, T) mask that is not a bounded band;
    another SDPA that is not rewritten keeps the reason in `node.meta["sdpa_band_rejected"]` for the handler.
    `baked` (a list) receives the (node, tensor) pairs whose values a band was read from.
    """
    def candidate(n):
        return n.op == "call_function" and n.target in _SDPA_TARGETS and isinstance(_bind(n)["attn_mask"], Node)

    if not any(candidate(n) for n in gm.graph.nodes):
        return gm
    gm = fx.GraphModule(gm, copy.deepcopy(gm.graph))
    x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
    example_len = x.shape[time_dim % x.dim()]
    dtype = x.dtype if x.dtype.is_floating_point else torch.get_default_dtype()
    changed = False
    for n in list(gm.graph.nodes):
        if not candidate(n):
            continue
        a = _bind(n)
        if a["dropout_p"] != 0 or a["is_causal"] or a["enable_gqa"]:
            n.meta[REJECTED] = "dropout_p, is_causal or enable_gqa together with attn_mask"
            continue
        nodes = _ancestors(a["attn_mask"])
        if nodes is None:
            n.meta[REJECTED] = "attn_mask depends on the input's values, not only on its length"
            continue
        if _written_from_outside(gm, nodes):
            n.meta[REJECTED] = "attn_mask is written in place by an op outside its own computation"
            continue
        mask_gm = _mask_function(gm, a["attn_mask"], nodes)

        def mask_fn(T, mask_gm=mask_gm):
            with torch.no_grad():
                return mask_gm(*_inputs_of_length(example_input, time_dim, T))
        try:
            band = find_band(mask_fn, example_len, dtype)
        except Exception as e:                           # the mask sub-graph fails at the probe length
            band = f"attn_mask could not be evaluated alone ({type(e).__name__}: {e})"
        if band is None:
            continue
        if isinstance(band, str):
            # A (T, T) mask at every length means S = T: key / value carry time, so the handler would refuse
            # the node anyway, but only after the mask's own `arange` had been refused with a vaguer message.
            raise UnsupportedOpError(n.name, f"attention over the time axis is not streamable ({band})")
        if baked is not None:
            baked += [(n.name, t) for t in _value_sources(gm, a["attn_mask"])]
        _splice(gm, n, a, *band)
        _erase_unused(gm, nodes)
        changed = True
    if changed:                                          # no eliminate_dead_code: fx would drop a kept in-place write
        gm.graph.lint()
    gm.recompile()
    return gm
