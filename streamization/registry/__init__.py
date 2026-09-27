"""Per-op extraction of TemporalSpec.

Each handler receives a NodeCtx (node + already classified inputs + shapes from the
multi-run ShapeProp) and returns a TemporalSpec, or raises UnsupportedOpError.

The package is split into the two halves of teaching the library an op:

    handlers/   NodeCtx -> TemporalSpec: what an op does to the time axis. One module per
                op family (`window`, `resample`, `recurrent`, `pointwise`, `shape`) over
                the shared `context`, `helpers` and `names`.
    recipes/    prepared input node -> output node: how to recompute the op on a buffered
                chunk. `emit` holds EmitCtx and the registration API, `builtin` the nine
                shipped recipes.

`tables` holds the Registry and its priority bands; `core` assembles both halves into it
and holds `extract`. This module is the public façade -- import from here, not from the
submodules.

To teach the library an op of your own, bind a handler to it and let the spec constructors
do the bookkeeping:

    from streamization.registry import handler_for, single_time_input, const_spec, window_spec

    @handler_for(MyCausalPool)
    def my_spec(ctx):
        a, t = single_time_input(ctx)
        if a is None:
            return const_spec(ctx)
        k = ctx.module.k
        return window_spec(ctx, t, k, 1, 1, k - 1, 0, 0.0, 0, {"type": "my_pool", "k": k})

A handler must return a fresh TemporalSpec per node -- later passes write into `spec.extra`,
so a cached or shared spec object would be mutated across nodes. Raise `ctx.err(reason)` for
"this cannot be streamed"; AxisTrackingError is reserved for a genuinely lost time axis.
"""
from __future__ import annotations

from .core import (extract, handler_for, install_builtins, register_handler,
                   register_pointwise, scoped)
from .handlers.context import NodeCtx
from .handlers.helpers import (bind_args, const_spec, elementwise_spec, forbidden,
                               layout_spec, norm_dim, ntuple, single_time_input,
                               spatial_index, tensor_rank)
from .handlers.resample import convt_spec, upsample_spec
from .handlers.window import window_spec
from .recipes.emit import ConvtOut, EmitCtx, lookup_recipe, recipe_for, register_recipe
from .tables import P_BUILTIN, P_FALLBACK, P_FORBIDDEN, P_USER, REGISTRY, Registry

__all__ = [
    # dispatch
    "NodeCtx", "extract", "Registry", "REGISTRY", "install_builtins",
    # registration
    "register_pointwise", "register_handler", "handler_for", "scoped",
    "P_USER", "P_FORBIDDEN", "P_BUILTIN", "P_FALLBACK",
    # spec constructors
    "const_spec", "elementwise_spec", "layout_spec", "window_spec", "convt_spec",
    "upsample_spec", "forbidden",
    # argument / shape helpers
    "single_time_input", "spatial_index", "bind_args", "ntuple", "norm_dim", "tensor_rank",
    # the emit half: how a spec's op is recomputed on a buffered chunk
    "EmitCtx", "ConvtOut", "register_recipe", "recipe_for", "lookup_recipe",
]
