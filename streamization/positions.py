"""Absolute positions over time, rewritten into a frame counter.

An absolute positional encoding reads the frame index: `torch.arange(x.size(t))` feeds a sinusoid, a rotary
angle or an `Embedding`, or a max-length table is sliced to the length, `self.pe[:, :x.size(t)]`. The index of
frame j is j, counted from the start of the sequence, and a streaming chunk only knows its own length, so both
forms are refused as they are (the length may only describe a shape, `axis.py`).

But the frame index is causal: it is the running count of frames so far, `cumsum(ones) - 1`, which streams as
`Kind.SCAN` with one accumulator frame. This pass rewrites the two forms into it before the analysis:

    arange(x.size(t))           ->  cumsum(ones_like(x reduced to its time axis, int64), 0) - 1
    table[..., :x.size(t), ...] ->  index_select(table, dim, <that frame index>)

after which every op between the index and the model's output is an ordinary op (a multiply, `sin` / `cos`,
`embedding`, ...), checked by its own handler. The counter is int64, so it stays exact over any stream length;
a float counter would stop at 2**24 frames. The sliced table bounds the stream as it bounds the offline model:
past its last row, `index_select` raises.

Only the exact forms are rewritten: an `arange` from 0 with step 1 to the length of a tensor along its time axis,
and a plain slice from 0 to that length of a tensor that does not depend on the input. Anything else
(`arange(T + 1)`, `arange(T - 1, -T, -1)`, a slice from an offset) is left alone and refused as before. So is a
slice that is still written in place (itself or a view of it) after `inplace.out_of_place`, which moves every other
write onto a clone: export's write into the table itself, which the copy of `index_select` would lose. So is an
`arange` that feeds the `attn_mask` of a fused attention: the mask is a function of the length, which
`sdpa_rewrite.py` reads as a band (it runs first), and the SDPA handler explains a mask it could not use.

Whose length `T` is, is never guessed. Either it is read directly (`y.size(d)`, `y.shape[d]`, `sym_size(y, d)`), or,
in a torch.export graph, where the length of an intermediate is written as arithmetic on the input's, it is the
very symbolic expression export recorded for that tensor's shape. Lengths that merely agree at the probed sizes
(`T // 2 * 2` at an even `T`) are not the same length. That `d` is the time axis is read off the shape probes of
`axis.py`; a dim that also varies with the batch size holds time folded into the batch and is left alone.

The counter does not read the values of its tensor, so it is marked (`node.meta["frame_counter"]`) and the
analysis keeps the receptive field finite, unlike that of a real running sum.
"""
from __future__ import annotations

import copy
import operator
import warnings
from typing import Optional

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.fx import Node

aten = torch.ops.aten

_ARANGE_FX = (torch.arange,)
_ARANGE_ATEN = tuple(getattr(aten.arange, o) for o in aten.arange.overloads() if not o.endswith("out"))
_SDPA = (F.scaled_dot_product_attention, aten.scaled_dot_product_attention.default)
_SYM_SIZE = (aten.sym_size.int,)
_SLICE = (aten.slice.Tensor,)


def _length_source(n) -> Optional[tuple]:
    """(x, d) when `n` is the size of tensor node `x` along dim `d`: x.size(d), x.shape[d], x.size()[d], sym_size."""
    if not isinstance(n, Node):
        return None
    if n.op == "call_method" and n.target == "size":
        d = n.args[1] if len(n.args) > 1 else n.kwargs.get("dim")
        return (n.args[0], d) if isinstance(d, int) and isinstance(n.args[0], Node) else None
    if n.op == "call_function" and n.target in _SYM_SIZE:
        return (n.args[0], n.args[1]) if isinstance(n.args[0], Node) else None
    if n.op == "call_function" and n.target is operator.getitem and isinstance(n.args[1], int):
        src = n.args[0]
        if not isinstance(src, Node):
            return None
        if src.op == "call_function" and src.target is getattr and src.args[1] == "shape":
            return src.args[0], n.args[1]
        if src.op == "call_method" and src.target == "size" and len(src.args) == 1 and not src.kwargs:
            return src.args[0], n.args[1]
    return None


def _arange_to_end(n: Node) -> Optional[tuple]:
    """(end, dtype) of an arange(0, end, 1) whose end is a node; None for any other arange."""
    if n.op != "call_function" or n.target not in _ARANGE_FX + _ARANGE_ATEN:
        return None
    names = ["start", "end", "step"] if len(n.args) >= 2 or (n.args and "end" in n.kwargs) else ["end"]
    b = {**dict(zip(names, n.args)), **n.kwargs}
    start, end, step = b.get("start", 0), b.get("end"), b.get("step", 1)
    if start not in (0, None) or step not in (1, None) or not isinstance(end, Node):
        return None
    dtype = b.get("dtype")
    if dtype is None and any(isinstance(v, float) for v in (start, step)):
        dtype = torch.get_default_dtype()       # arange(0., T) is a float range
    return end, dtype


def _slice_to_length(n: Node, rank_of) -> Optional[tuple]:
    """(table, dim, end) when `n` slices `table` from 0 to the node `end` along one dim and leaves the others whole."""
    if n.op == "call_function" and n.target in _SLICE:
        b = dict(zip(["self", "dim", "start", "end", "step"], n.args))
        b.update(n.kwargs)
        if b.get("start") not in (None, 0) or b.get("step", 1) != 1 or not isinstance(b.get("end"), Node):
            return None
        return b["self"], b.get("dim", 0), b["end"]
    if not (n.op == "call_function" and n.target is operator.getitem):
        return None
    table, idx = n.args
    idx = idx if isinstance(idx, tuple) else (idx,)
    if not all(isinstance(e, slice) or e is Ellipsis for e in idx) or sum(e is Ellipsis for e in idx) > 1:
        return None
    hits = [i for i, e in enumerate(idx) if isinstance(e, slice) and isinstance(e.stop, Node)]
    whole = [i for i, e in enumerate(idx) if isinstance(e, slice) and e == slice(None)]
    if len(hits) != 1 or len(hits) + len(whole) + (Ellipsis in idx) != len(idx):
        return None
    i, e = hits[0], idx[hits[0]]
    if e.start not in (None, 0) or e.step not in (None, 1):
        return None
    if Ellipsis in idx and i > idx.index(Ellipsis):
        rank = rank_of(table)
        if rank is None:
            return None
        i = rank - (len(idx) - i)
    return table, i, e.stop


def _is_constant(n: Node) -> bool:
    """`n` is computed without reading any input (parameters, buffers and ops on them)."""
    seen, stack = set(), [n]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        if m.op == "placeholder":
            return False
        stack += m.all_input_nodes
    return True


def _mask_ancestors(gm: fx.GraphModule) -> set:
    """Every node an SDPA `attn_mask` is computed from."""
    out, stack = set(), []
    for n in gm.graph.nodes:
        if n.op == "call_function" and n.target in _SDPA:
            m = n.args[3] if len(n.args) > 3 else n.kwargs.get("attn_mask")
            if isinstance(m, Node):
                stack.append(m)
    while stack:
        m = stack.pop()
        if m not in out:
            out.add(m)
            stack += m.all_input_nodes
    return out


def _candidates(gm: fx.GraphModule, rank_of) -> list:
    """[(node, end, dtype, table)] for every arange(0, end, 1) (table None) and every slice of a constant to `end`
    (table = (node, dim)), with `end` a node; whether `end` is a time length is decided afterwards."""
    skip = _mask_ancestors(gm)
    out = []
    for n in gm.graph.nodes:
        if n in skip:
            continue
        ar = _arange_to_end(n)
        if ar is not None:
            out.append((n, *ar, None))
            continue
        sl = _slice_to_length(n, rank_of)
        if sl is not None and isinstance(sl[0], Node) and _is_constant(sl[0]):
            out.append((n, sl[2], None, sl[:2]))
    return out


def _time_length_owner(gm: fx.GraphModule, n: Node, end: Node, runs: dict) -> Optional[tuple]:
    """(y, d, rank): a tensor whose time axis `end` is the length of, or None.

    Of several tensors with the same symbolic length (same frames at every length) the first is taken: it is the
    least delayed along a chain that keeps the length, so the counter adds no lookahead of its own.
    """
    def owner(y):
        r = runs.get(y.name)
        s = r.base if r is not None else None
        if not (isinstance(s, tuple) and all(isinstance(v, int) for v in s)) or not isinstance(r.time_dim, int):
            return None
        if r.batch_dim == r.time_dim:
            return None                      # time folded into the batch dim: its row index is not a position
        return r.time_dim, len(s)

    src = _length_source(end)
    if src is not None:
        y, d = src
        o = owner(y)
        if o is not None and (d + o[1] if d < 0 else d) == o[0]:
            return y, o[0], o[1]
    want = end.meta.get("val")               # recorded by torch.export; a symbolically traced graph has none
    if not isinstance(want, torch.SymInt):
        return None
    for y in gm.graph.nodes:
        if y is n:
            break
        o, val = owner(y), y.meta.get("val")
        if o is not None and isinstance(val, torch.Tensor) and val.dim() == o[1] and str(val.shape[o[0]]) == str(want):
            return y, o[0], o[1]
    return None


def _frame_count(g: fx.Graph, y: Node, d: int, rank: int) -> Node:
    """The running count 1, 2, .. of the frames of `y` along its time dim `d`, int64 of shape (T,)."""
    sel = y
    for i in reversed(range(rank)):
        if i != d:
            sel = g.call_function(aten.select.int, (sel, i, 0))
    ones = g.call_function(aten.ones_like.default, (sel,), {"dtype": torch.int64})
    run = g.call_function(aten.cumsum.default, (ones, 0))
    run.meta["frame_counter"] = True
    return run


# ops that may return their input or a view of it
_ALIASING = {"getitem", "view", "view_as", "reshape", "reshape_as", "_unsafe_view", "unsqueeze", "squeeze", "flatten",
             "unflatten", "transpose", "permute", "movedim", "moveaxis", "swapaxes", "swapdims", "t", "expand",
             "expand_as", "slice", "select", "narrow", "detach", "alias", "contiguous", "to", "type", "type_as",
             "long", "float", "double", "int"}


def _written_in_place(n: Node) -> bool:
    """An in-place op writes to `n` or to a view of it."""
    seen, stack = set(), [n]
    while stack:
        a = stack.pop()
        if a in seen:
            continue
        seen.add(a)
        for u in a.users:
            if u.op not in ("call_method", "call_function") or not u.args:
                continue
            name = u.target if u.op == "call_method" else getattr(u.target, "__name__", "").split(".")[0]
            if u.args[0] is a and (name == "setitem" or (name.endswith("_") and not name.endswith("__"))):
                return True
            if name in _ALIASING:
                stack.append(u)
    return False


_INT_OPS = {operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod, operator.neg, operator.truediv,
            operator.getitem}


def _erase_unused_length(g: fx.Graph, n) -> None:
    """Drop the length computation the rewrite left without users: shape reads and the int arithmetic on them."""
    stack = [n]
    while stack:
        m = stack.pop()
        if not isinstance(m, Node) or m.users:
            continue
        pure = (_length_source(m) is not None or (m.op == "call_function" and m.target is getattr)
                or (m.op == "call_method" and m.target == "size")
                or (m.op == "call_function" and m.target in _INT_OPS))
        if not pure:
            continue
        ins = m.all_input_nodes
        g.erase_node(m)
        stack += ins


def positions_as_frame_index(gm: fx.GraphModule, example_input, time_dim: int = -1, batch_dim: Optional[int] = 0,
                             length_step: Optional[int] = None) -> fx.GraphModule:
    """Rewrite `arange(length)` and `table[:length]` over the time axis into the int64 frame counter.

    Returns `gm` itself when there is nothing to rewrite; otherwise a new GraphModule sharing `gm`'s parameters.
    """
    from . import _buffers_preserved
    from .axis import run_shape_props

    if not _candidates(gm, lambda n: 0):     # any rank will do to see whether there is a candidate at all
        return gm
    out = fx.GraphModule(gm, copy.deepcopy(gm.graph))
    try:
        # on the copy, inside its own guard: a top-level buffer is an entry of each GraphModule's own table
        with _buffers_preserved(gm), _buffers_preserved(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # classify_graph runs the same probes and gives the same warnings
            runs = run_shape_props(out, example_input, time_dim, batch_dim, length_step)
    except Exception:                        # the graph does not run at the probe lengths: classify_graph says why
        return gm

    def rank_of(n):
        r = runs.get(n.name) if isinstance(n, Node) else None
        s = r.base if r is not None else None
        return len(s) if isinstance(s, tuple) and all(isinstance(v, int) for v in s) else None

    g = out.graph
    counts: dict = {}
    for n, end, dtype, table in _candidates(out, rank_of):
        found = _time_length_owner(out, n, end, runs)
        if found is None or (table is not None and rank_of(table[0]) is None) or _written_in_place(n):
            continue                         # not a frame index we can stand in for: the analysis decides as before
        y, d, rank = found
        with g.inserting_before(n):
            if (y, d) not in counts:
                counts[(y, d)] = _frame_count(g, y, d, rank)
            # the count is shared, the index is not: arange gives a new tensor, which the model may write in place
            new = g.call_function(aten.sub.Tensor, (counts[(y, d)], 1))
            if table is not None:
                tab, dim = table
                new = g.call_function(aten.index_select.default, (tab, dim % rank_of(tab), new))
            elif dtype not in (None, torch.int64):
                new = g.call_function(aten._to_copy.default, (new,), {"dtype": dtype})
        n.replace_all_uses_with(new)
        g.erase_node(n)
        _erase_unused_length(g, end)
    if not counts:
        return gm
    g.lint()
    out.recompile()
    return out
