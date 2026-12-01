"""The steady-state graph: `forward_gm` specialised to one hop, batch and warmed-up state.

`forward_gm` computes every length at run time -- `size`, `sub`, `max` nodes on python ints
-- and wraps each temporal op in a `narrow` / `pad`, because during warm-up the FIFOs are
still filling and every call has different shapes. Once the stream is warm and the hop is a
multiple of `min_hop`, every one of those lengths is the same on every call (the affine-
counts argument of the analysis), so:

* each python-int node is a constant;
* the `narrow` that keeps a conv's first `n_out` frames keeps all of them, and the `pad`
  that lengthens a short buffer pads zero frames -- both are no-ops, and they are exactly
  what sits between a `dequantize`, a conv and its `quantize`, hiding the pattern a
  backend's lowering matches;
* a state that is empty in steady state (a conv with `k == s`, a spent crop counter) only
  ever feeds a zero-length `cat` member and can leave the signature.

`build_steady` finds the warm-up length, runs `forward_gm` once on steady inputs and
rebuilds the graph with all of that folded away. The result is numerically the same graph
-- the ops that remain are the ops that ran -- so it matches `forward_gm` bit for bit, and
`torch.export` gives a static `ExportedProgram` ready for a backend.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.fx import Node
from torch.utils._pytree import tree_flatten

from .temporal import StreamizeResult


@dataclass
class WarmupGraph:
    """`forward_gm` frozen at one warm-up call: `gm.forward(x_chunk, *states[state_names]) -> (y, *all states')`.

    A warm-up call starts from states the steady graph never sees (FIFOs still filling), so it gets its own
    static graph. Its inputs drop the states that are empty at that call; its outputs are every state, because
    a state empty before the call can be filled by it (`output_names`)."""

    gm: fx.GraphModule
    call: int
    state_names: list                 # input states (non-empty at this call), in state_specs order
    output_names: list                # every state, in state_specs order
    input_shape: tuple
    input_dtype: torch.dtype
    state_shapes: list = field(default_factory=list)
    state_dtypes: list = field(default_factory=list)

    def example_inputs(self) -> tuple:
        x = torch.zeros(self.input_shape, dtype=self.input_dtype)
        return (x, *(torch.zeros(s, dtype=d) for s, d in zip(self.state_shapes, self.state_dtypes)))

    def export(self) -> torch.export.ExportedProgram:
        """A static `ExportedProgram` of `gm`, ready for the backend that runs the steady graph."""
        return _export_static(self.gm, self.example_inputs())


@dataclass
class SteadyGraph:
    """`gm.forward(x_chunk, *states) -> (y, *states')` for chunks of exactly `hop` frames, after `warmup_calls` calls."""

    gm: fx.GraphModule
    hop: int
    batch_size: Optional[int]
    warmup_calls: int
    state_names: list                 # the states `gm` takes and returns, in order (a subset of state_specs)
    input_shape: tuple
    input_dtype: torch.dtype
    state_shapes: list = field(default_factory=list)
    state_dtypes: list = field(default_factory=list)
    warmup: list = field(default_factory=list)   # one WarmupGraph per warm-up call (static_warmup=True)

    def example_inputs(self) -> tuple:
        x = torch.zeros(self.input_shape, dtype=self.input_dtype)
        return (x, *(torch.zeros(s, dtype=d) for s, d in zip(self.state_shapes, self.state_dtypes)))

    def export(self) -> torch.export.ExportedProgram:
        """A static `ExportedProgram` of `gm`, the input a PT2E backend lowering expects.

        The streamization:: RNN ops become ATen ones again (`rnn_ops.rnn_ops_to_aten`): a backend knows those,
        and at fixed shapes nothing is lost when export specialises the sequence length."""
        return _export_static(self.gm, self.example_inputs())


def _export_static(gm: fx.GraphModule, example_inputs: tuple) -> torch.export.ExportedProgram:
    import copy
    from .rnn_ops import OPAQUE_RNN_OPS, rnn_ops_to_aten
    if any(n.op == "call_function" and n.target in OPAQUE_RNN_OPS for n in gm.graph.nodes):
        gm = rnn_ops_to_aten(copy.deepcopy(gm))
    return torch.export.export(gm, example_inputs)


# --------------------------------------------------------------------------------------
# warm-up
# --------------------------------------------------------------------------------------


def _shapes(tensors) -> tuple:
    return tuple(tuple(t.shape) for t in tree_flatten(tensors)[0] if isinstance(t, torch.Tensor))


def warm_up(result: StreamizeResult, hop: int, batch_size: Optional[int]) -> tuple:
    """(warm-up calls W, the states before each call 0..W, the chunk shape).

    Runs `forward_gm` on zeros until well past the analysis horizon `T_max`, which covers every
    emission delay (`T_warm`), so every count is affine in T by then, and returns the first call
    after which no shape changes any more. Only shapes matter, so the values are irrelevant.
    """
    an = result.analysis.analysis
    shape = list(result.input_shape)
    shape[result.time_dim] = hop
    if batch_size is not None and result.batch_dim is not None:
        shape[result.batch_dim] = batch_size
    chunk = torch.zeros(shape, dtype=result.input_dtype)
    n_calls = -(-(an.T_max + 2 * hop) // hop) + 1
    states = result.init_state(batch_size)
    history = []                        # (shapes of states before the call, shapes of the call's outputs)
    snapshots = []
    for _ in range(n_calls):
        snapshots.append(states)
        out = result.forward_gm(chunk, *states)
        history.append((_shapes(states), _shapes(out)))
        states = list(out[1:])
    last = history[-1]
    W = len(history) - 1
    while W > 0 and history[W - 1] == last:
        W -= 1
    if W >= len(history) - 2:
        raise RuntimeError("the stream did not reach a steady state within the analysis horizon")
    return W, snapshots[:W + 1], tuple(shape)


# --------------------------------------------------------------------------------------
# specialisation
# --------------------------------------------------------------------------------------


class _Record(fx.Interpreter):
    def __init__(self, gm):
        super().__init__(gm)
        self.values: dict = {}

    def run_node(self, n):
        v = super().run_node(n)
        self.values[n] = v
        return v


def _is_const(v) -> bool:
    return isinstance(v, (bool, int)) and not isinstance(v, torch.Tensor)


def _time_len(v, dim) -> Optional[int]:
    return v.shape[dim] if isinstance(v, torch.Tensor) and v.dim() > dim else None


def _is_narrow(n: Node) -> bool:
    return (n.op == "call_method" and n.target == "narrow") or (n.op == "call_function" and n.target is torch.narrow)


def specialize(gm: fx.GraphModule, example_args: tuple, state_names: list, keep_outputs: bool = False) -> tuple:
    """Fold `gm` at `example_args` into a static graph. Returns (GraphModule, kept state names).

    `example_args` is (x, *states) with `states` in `state_names` order; a state tensor with
    zero elements is dropped from both ends of the signature -- in steady state it stays empty.
    `keep_outputs` keeps every state among the outputs (a warm-up call can fill an empty one).
    """
    rec = _Record(gm)
    rec.run(*example_args)
    val = rec.values
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    x_ph, state_ph = placeholders[0], placeholders[1:]
    drop = {ph for ph, t in zip(state_ph, example_args[1:]) if t.numel() == 0}

    g = fx.Graph()
    env: dict = {}                     # old node -> new node, or a python constant
    empty_of: dict = {}                # old node -> the dropped state it is (an identity view of)
    empties: dict = {}                 # dropped state -> its in-graph stand-in, made on first use

    def ref(a):
        """The new-graph value of old node `a`. A dropped state that an op still reads -- a CONVT
        tail padded up to n*s frames -- is empty on every steady call, so a constant empty tensor
        of its shape (made from x, for x's device) stands in for it."""
        if a not in empty_of:
            return env[a]
        ph = empty_of[a]
        if ph not in empties:
            t = val[ph]
            empties[ph] = g.call_method("new_zeros", (env[x_ph], tuple(t.shape)), {"dtype": t.dtype})
        return empties[ph]

    def arg(a):
        return fx.node.map_arg(a, ref)

    def alias(n, src):                 # n is the same value as src
        if src in empty_of:
            empty_of[n] = empty_of[src]
        else:
            env[n] = env[src]

    for n in gm.graph.nodes:
        v = val.get(n)
        if n.op == "placeholder":
            if n in drop:
                empty_of[n] = n
                continue
            env[n] = g.placeholder(n.name)
            env[n].meta = dict(n.meta)
            continue
        if n.op == "output":
            y, *outs = n.args[0]
            kept = [o for ph, o in zip(state_ph, outs) if keep_outputs or ph not in drop]
            g.output((arg(y), *arg(tuple(kept))))
            continue
        if _is_const(v):               # size / sub / max / floordiv / gt on python ints
            env[n] = v
            continue
        if _is_narrow(n):              # narrow(x, d, 0, L) that keeps the whole axis
            src = n.args[0]
            if isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(val[src].shape):
                alias(n, src)
                continue
        if n.op == "call_function" and n.target is F.pad:
            if all(p == 0 for p in arg(n.args[1])):
                alias(n, n.args[0])
                continue
        if n.op == "call_function" and n.target is torch.cat:
            d = n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", 0)
            # a member with nothing along the cat dim adds nothing; one that is empty only along another dim
            # (a warm-up call's zero frames, concatenated along channels) still carries the channels
            parts = [p for p in n.args[0] if not (isinstance(val.get(p), torch.Tensor) and val[p].dim() > 0
                                                  and val[p].shape[d] == 0)]
            if not parts:              # everything empty: keep one empty member for the shape
                parts = list(n.args[0][:1])
            if len(parts) == 1:
                alias(n, parts[0])
                continue
            new = g.call_function(torch.cat, ([ref(p) for p in parts], d))
            new.meta = dict(n.meta)
            env[n] = new
            continue
        env[n] = g.node_copy(n, ref)

    out = fx.GraphModule(gm, g, class_name="StreamSteady")
    out.graph.eliminate_dead_code()
    out.graph.lint()
    out.recompile()
    kept = [name for ph, name in zip(state_ph, state_names) if ph not in drop]
    return out, kept


# --------------------------------------------------------------------------------------
# entry
# --------------------------------------------------------------------------------------


def build_steady(result: StreamizeResult, hop: Optional[int] = None, batch_size: Optional[int] = None,
                 static_warmup: bool = False) -> SteadyGraph:
    """Specialise `result.forward_gm` to steady state at `hop` frames per call and batch `batch_size`.

    `static_warmup` also freezes each of the W warm-up calls into its own static graph (`SteadyGraph.warmup`),
    so a backend can run the stream from its first call: the warm-up otherwise runs eagerly on the q/dq graph,
    whose rounding can differ from the backend's, and an RNN carries such a difference indefinitely.
    """
    hop = result.hop if hop is None else hop
    if hop <= 0 or hop % result.min_hop != 0:
        raise ValueError(f"hop={hop} must be a positive multiple of the minimal hop {result.min_hop}: "
                         "otherwise the per-call shapes are periodic, not constant")
    if batch_size is None:
        batch_size = result.example_batch
    from . import _buffers_preserved
    with _buffers_preserved(result.forward_gm):     # runs on zeros, and the observers / counters are the model's own
        return _specialized(result, hop, batch_size, static_warmup)


def _specialized(result: StreamizeResult, hop: int, batch_size: Optional[int], static_warmup: bool) -> SteadyGraph:
    W, snapshots, chunk_shape = warm_up(result, hop, batch_size)
    names = [s.name for s in result.state_specs]
    x = torch.zeros(chunk_shape, dtype=result.input_dtype)
    warmup = []
    if static_warmup:
        for k in range(W):
            wgm, wkept = specialize(result.forward_gm, (x, *snapshots[k]), names, keep_outputs=True)
            by = dict(zip(names, snapshots[k]))
            warmup.append(WarmupGraph(gm=wgm, call=k, state_names=wkept, output_names=list(names),
                                      input_shape=chunk_shape, input_dtype=result.input_dtype,
                                      state_shapes=[tuple(by[n].shape) for n in wkept],
                                      state_dtypes=[by[n].dtype for n in wkept]))
    states = snapshots[W]
    gm, kept = specialize(result.forward_gm, (x, *states), names)
    by_name = dict(zip(names, states))
    return SteadyGraph(gm=gm, hop=hop, batch_size=batch_size, warmup_calls=W, state_names=kept,
                       input_shape=chunk_shape, input_dtype=result.input_dtype,
                       state_shapes=[tuple(by_name[k].shape) for k in kept],
                       state_dtypes=[by_name[k].dtype for k in kept], warmup=warmup)
