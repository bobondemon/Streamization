"""Per-op extraction of TemporalSpec.

Each handler receives a NodeCtx (node + already classified inputs + shapes from the
multi-run ShapeProp) and returns a TemporalSpec, or raises UnsupportedOpError.

The handlers live in sibling modules by op family -- `window` (conv / pool / pad),
`resample` (transposed conv / upsample), `recurrent`, `shape` (indexing and shape
arithmetic) and `pointwise` -- over the shared `context` and `helpers`. `tables` holds the
Registry and its priority bands; `core` assembles the builtins and holds `extract`.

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

from .context import NodeCtx
from .emit import (ConvtOut, EmitCtx, compute_for, lookup_compute,
                   register_compute)
from .core import (extract, handler_for, install_builtins, register_handler,
                   register_pointwise, scoped)
from .helpers import (bind_args, const_spec, elementwise_spec, forbidden, layout_spec,
                      norm_dim, ntuple, single_time_input, spatial_index, tensor_rank)
from .resample import convt_spec, upsample_spec
from .tables import P_BUILTIN, P_FALLBACK, P_FORBIDDEN, P_USER, REGISTRY, Registry
from .window import window_spec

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
    "EmitCtx", "ConvtOut", "register_compute", "compute_for", "lookup_compute",
]
