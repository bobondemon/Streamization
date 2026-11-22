"""Graphs from torch.export and PT2E quantization.

`ep.module()` -- and what `prepare_pt2e` / `convert_pt2e` return from it -- is an ordinary
fx.GraphModule whose nodes call ATen OpOverloads (`aten.conv1d.default`) instead of the
Python API. The registry handles those ops directly (`registry/handlers/aten.py`,
`registry/handlers/quant.py`); what this module removes is the export scaffolding that is
not an op at all:

* the `_guards_fn` call_module and `aten._assert_*` nodes. They check the input shapes the
  program was exported for, and a streaming chunk is shorter than any of them;
* the pytree codegen, which flattens the output into a tuple and unflattens it again in
  `forward`. The builder writes a plain graph, so the output structure is restored here
  and both graphs return the same thing;
* dead nodes, which export keeps and which the analysis would otherwise reject (a
  squeeze of an RNN's final state that nothing reads still "consumes" it).
"""
from __future__ import annotations

import copy

from typing import Optional

import torch
import torch.fx as fx
from torch.fx.graph import CodeGen


def _aten_ops(*names) -> frozenset:
    out = set()
    for name in names:
        packet = getattr(torch.ops.aten, name, None)
        if packet is not None:
            out.update(getattr(packet, o) for o in packet.overloads())
    return frozenset(out)


# ops that only check shapes / values and return None
_ASSERT_OPS = _aten_ops("_assert_tensor_metadata", "_assert_scalar", "_assert_async",
                        "sym_constrain_range", "sym_constrain_range_for_size")


def _is_scaffolding(gm: fx.GraphModule, n: fx.Node) -> bool:
    if n.users:
        return False
    if n.op == "call_module":
        return type(gm.get_submodule(n.target)).__name__ == "GuardsFn"
    if n.op == "call_function":
        return n.target in _ASSERT_OPS
    return False


def normalize_exported(gm: fx.GraphModule, prune: bool = True) -> fx.GraphModule:
    """Strip export guards / asserts and the pytree codegen. Returns `gm` itself when there is none.

    `prune=False` leaves the dead nodes to the caller: `streamize` first has to make in-place writes visible
    (`inplace.out_of_place`), since until then an unused `a.add_(1)` is a dead node.

    The result is a new GraphModule sharing `gm`'s parameters; `gm` is left untouched.
    """
    codegen = gm.graph._codegen
    pytree = type(codegen).__name__ == "_PyTreeCodeGen"
    drop = [n for n in gm.graph.nodes if _is_scaffolding(gm, n)]
    if not drop and not pytree:
        return gm
    g = fx.Graph()
    env: dict = {}
    for n in gm.graph.nodes:
        if n in drop:
            continue
        if n.op == "output":
            out = fx.node.map_arg(n.args[0], env.__getitem__)
            if pytree and codegen.pytree_info.out_spec is not None:
                out = torch.utils._pytree.tree_unflatten(list(out), codegen.pytree_info.out_spec)
            g.output(out)
            continue
        env[n] = g.node_copy(n, env.__getitem__)
    g._codegen = CodeGen()
    out = fx.GraphModule(gm, g)
    if prune:
        out.graph.eliminate_dead_code()   # export keeps unused nodes, e.g. a squeeze of an RNN's final state
    out.recompile()
    return out


def exported_module(ep) -> fx.GraphModule:
    """`ep.module()` without the runtime input-shape guard."""
    try:
        return ep.module(check_guards=False)
    except TypeError:                 # torch without the check_guards flag: the guard node is stripped later
        return ep.module()


def bake_parametrizations(model: torch.nn.Module) -> torch.nn.Module:
    """`model` with every `torch.nn.utils.parametrize` parametrization (weight_norm, spectral_norm, ...) folded into a
    plain tensor. torch.export writes a parametrization into the graph as ops on the parameters, which would be
    recomputed every frame; folded, the graph holds the weight itself. A parametrized model is deep-copied first,
    so the caller's is left as it was.
    """
    from torch.nn.utils import parametrize
    if not any(parametrize.is_parametrized(m) for m in model.modules()):
        return model
    model = copy.deepcopy(model)
    for m in list(model.modules()):
        if parametrize.is_parametrized(m):
            cls = type(m)       # the copy shares the caller's injected `Parametrized*` class, and removal edits that class
            m.__class__ = type(cls.__name__, cls.__bases__, dict(cls.__dict__))
            for name in list(m.parametrizations.keys()):
                parametrize.remove_parametrizations(m, name, leave_parametrized=True)
    return model


def export_for_streaming(model: torch.nn.Module, example_input, time_dim: int = -1,
                         batch_dim: Optional[int] = 0, strict: bool = False,
                         subpixel_convtranspose: bool = False) -> fx.GraphModule:
    """torch.export `model` with a dynamic time (and batch) axis, ready for `prepare_pt2e` or `streamize`.

    The time axis must be dynamic -- `streamize` runs the graph at a second length to find
    it, and a graph exported for one length has that length baked into its view sizes.
    torch.export specialises a size-1 axis, so give an example batch of at least 2 if the
    batch axis should stay dynamic.

    `subpixel_convtranspose`: rewrite every transposed conv into its sub-pixel form first
    (`streamization.rewrite`), so that a quantizer sees plain convs and the stream has no
    float overlap-add. Use it before `prepare_pt2e` when the model will be quantized.

    1d max-pools are exported as the equal 2d ones (`rewrite.maxpool1d_as_2d`): torch.export
    specialises the time length of a max_pool1d. For the same reason every nn.GRU / LSTM / RNN
    is exported as a `streamization::` op with the ATen schema (`rnn_ops.opaque_rnns`).

    Parametrizations (weight_norm, spectral_norm) are folded into plain weights first (`bake_parametrizations`).
    """
    from .rewrite import maxpool1d_as_2d, subpixel_convtranspose as subpixel
    from .rnn_ops import opaque_rnns
    from .tracing import AUGMENTED, symbolic_trace
    model = bake_parametrizations(model)
    try:                                          # both rewrites need an fx graph of the model
        gm = model if isinstance(model, fx.GraphModule) else symbolic_trace(model)
    except Exception:
        gm = None
    if gm is not None and any(AUGMENTED in n.meta for n in gm.graph.nodes):
        from .inplace import out_of_place         # export only sees the trace: refuse a `+=` the trace has lost
        out_of_place(gm, example_input, time_dim, batch_dim)
    if gm is None and subpixel_convtranspose:     # not symbolically traceable: rewrite an exported graph
        gm = normalize_exported(export_for_streaming(model, example_input, time_dim, batch_dim, strict))
    if gm is not None:
        if subpixel_convtranspose:
            gm = subpixel(gm)
        model = maxpool1d_as_2d(gm)               # torch.export would specialise the length of a max_pool1d
    x = example_input[0] if isinstance(example_input, (tuple, list)) else example_input
    args = tuple(example_input) if isinstance(example_input, (tuple, list)) else (example_input,)
    dims = {time_dim % x.dim(): torch.export.Dim.AUTO}
    if batch_dim is not None and batch_dim % x.dim() not in dims:
        dims[batch_dim % x.dim()] = torch.export.Dim.AUTO
    dynamic = (dims,) + (None,) * (len(args) - 1)
    with opaque_rnns(model):                      # torch.export would specialise an RNN's sequence length
        ep = torch.export.export(model, args, dynamic_shapes=dynamic, strict=strict)
    return exported_module(ep)
