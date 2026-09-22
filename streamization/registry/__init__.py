"""Per-op extraction of TemporalSpec.

Each handler receives a NodeCtx (node + already classified inputs + shapes from the
multi-run ShapeProp) and returns a TemporalSpec, or raises UnsupportedOpError.

The handlers live in sibling modules by op family -- `window` (conv / pool / pad),
`resample` (transposed conv / upsample), `recurrent`, `shape` (indexing and shape
arithmetic) and `pointwise` -- over the shared `context` and `helpers`. `core` assembles
them into the three dispatch tables and holds `extract`.
"""
from __future__ import annotations

from .context import NodeCtx
from .core import (FUNCTION_TABLE, METHOD_TABLE, MODULE_TABLE, _lookup_module, extract,
                   register_handler, register_pointwise)
from .helpers import (_bind, _const, _elementwise, _forbidden, _layout, _norm_dim, _ntuple,
                      _single_time_input, _spatial_index, _tensor_rank)
from .resample import _convt_spec, _upsample_spec
from .window import _window_spec

__all__ = [
    "NodeCtx", "extract", "register_pointwise", "register_handler",
    "FUNCTION_TABLE", "METHOD_TABLE", "MODULE_TABLE",
]
