"""The built-in recipes -- the emit half of every op the library ships.

Each is the body of one branch of the if-chains that used to live in builder.py, moved
here unchanged so that a third-party recipe registers the same way a built-in one does.

The RNN deliberately has no recipe: emit_rnn builds its hidden state from info.states,
emits a select() gate and stores a tuple into the environment, so there is nothing a table
could usefully swap out. It reads spec.recipe_args["lstm"] directly.
"""
from __future__ import annotations

import torch.nn.functional as F
from torch.fx import Node

from ...errors import UnsupportedOpError
from ...temporal import Kind
from ...wrappers import AddBias, FnConvT, StreamConv, StreamConvT, StreamPool, zero_time
from .emit import ConvtOut, EmitCtx
from ..tables import P_BUILTIN


# --------------------------------------------------------------------------------------
# WINDOW: conv / pool / pad
# --------------------------------------------------------------------------------------


def conv_module(ec: EmitCtx):
    c = ec.recipe_args
    m = ec.submodule(c["target"])
    name = ec.new_module(f"{c['target']}__stream", StreamConv(m, c["nd"], ec.ki))
    return ec.call_module(name, (ec.x,))


def pool_module(ec: EmitCtx):
    c = ec.recipe_args
    m = ec.submodule(c["target"])
    w = StreamPool(c["kind"], c["nd"], ec.ki, m.kernel_size, m.stride, m.padding,
                   getattr(m, "dilation", 1), getattr(m, "count_include_pad", True),
                   getattr(m, "divisor_override", None))
    name = ec.new_module(f"{c['target']}__stream", w)
    return ec.call_module(name, (ec.x,))


def conv_fn(ec: EmitCtx):
    c = ec.recipe_args
    b = c["bound"]
    nd = c["nd"]
    pad = b["padding"]
    if isinstance(pad, str):
        if pad == "same" and nd == 2:
            raise UnsupportedOpError(ec.name, "functional conv2d with padding='same' is not supported; use nn.Conv2d")
        pad = 0
    # bind_args has already normalised everything into positional form, so re-emitting the
    # original target without its kwargs is safe here -- it would not be for an op with
    # mandatory keyword arguments.
    args = (ec.x, ec.lookup(b["weight"]), ec.value(b["bias"]),
            b["stride"], zero_time(pad, nd, ec.ki), b["dilation"], b["groups"])
    return ec.call_function(ec.target, args)


def pool_fn(ec: EmitCtx):
    c = ec.recipe_args
    b = c["bound"]
    nd = c["nd"]
    if c["kind"] == "max":
        w = StreamPool("max", nd, ec.ki, b["kernel_size"], b["stride"], b["padding"], b["dilation"])
    else:
        w = StreamPool("avg", nd, ec.ki, b["kernel_size"], b["stride"], b["padding"], 1,
                       b["count_include_pad"], b["divisor_override"])
    name = ec.new_module(f"{ec.name}__stream", w)
    return ec.call_module(name, (ec.x,))


def pad(ec: EmitCtx):
    """A pure FIFO: the time-axis padding is already in the buffer, so zero it here."""
    c = ec.recipe_args
    amounts = list(c["pad"])
    e = c["e"]
    if 2 * e + 1 < len(amounts):
        amounts[2 * e] = 0
        amounts[2 * e + 1] = 0
    if not any(amounts):
        return ec.x
    kw = {"mode": c["mode"]}
    if c["value"] is not None:
        kw["value"] = c["value"]
    return ec.call_function(F.pad, (ec.x, tuple(amounts)), kw)


# --------------------------------------------------------------------------------------
# CONVT: the bias is added after the overlap-add, so the recipe hands it back
# --------------------------------------------------------------------------------------


def convt_module(ec: EmitCtx) -> ConvtOut:
    c = ec.recipe_args
    m = ec.submodule(c["target"])
    name = ec.new_module(f"{c['target']}__stream", StreamConvT(m, c["nd"], ec.ki))
    return ConvtOut(ec.call_module(name, (ec.x,)), AddBias(c["nd"], m))


def convt_fn(ec: EmitCtx) -> ConvtOut:
    c = ec.recipe_args
    b = c["bound"]
    nd = c["nd"]
    w = FnConvT(nd, ec.ki, b["stride"], b["padding"], b["output_padding"], b["groups"], b["dilation"])
    name = ec.new_module(f"{ec.name}__stream", w)
    full = ec.call_module(name, (ec.x, ec.lookup(b["weight"])))
    bias_args = (ec.lookup(b["bias"]),) if isinstance(b["bias"], Node) else ()
    return ConvtOut(full, AddBias(nd, None), bias_args)


# --------------------------------------------------------------------------------------
# UPSAMPLE
# --------------------------------------------------------------------------------------


def upsample_module(ec: EmitCtx):
    return ec.call_module(ec.keep_module(ec.target), (ec.x,))


def interpolate_fn(ec: EmitCtx):
    return ec.copy_node({ec.src: ec.x})


# --------------------------------------------------------------------------------------


_RECIPES = {
    Kind.WINDOW: {"conv_module": conv_module, "pool_module": pool_module,
                  "conv_fn": conv_fn, "pool_fn": pool_fn, "pad": pad},
    Kind.CONVT: {"convt_module": convt_module, "convt_fn": convt_fn},
    Kind.UPSAMPLE: {"upsample_module": upsample_module, "interpolate_fn": interpolate_fn},
}


def install(reg) -> None:
    for kind, by_type in _RECIPES.items():
        for type_name, recipe in by_type.items():
            reg.recipe(kind, type_name, recipe, priority=P_BUILTIN)
