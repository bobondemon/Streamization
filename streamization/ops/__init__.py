"""Ops and layers to put *in your model* before streamizing it, whose streaming support is built in.

The rest of the package converts a model you wrote; these are the few building blocks the library ships for the model itself --
running and sliding statistics over time that have no plain-torch form the tool can stream:

* `linear_scan`               the recurrence s_j = decay * s_{j-1} + x_j, a `torch.library` custom op (Kind.SCAN)
* `CumulativeMean`            running mean over time (a causal global average pool)
* `CumulativeLayerNorm`       cLN, the causal `GroupNorm(1, C)`
* `ExponentialMovingAverage`  built on `linear_scan`
* `SlidingWindowStat`         mean / sum / var / std / max / min over a sliding window (Tensor.unfold, Kind.WINDOW)
* `window_attention`, `WindowAttention`  attention over `past` frames back and `future` ahead (pad + unfold, Kind.WINDOW)
* `retention`, `MultiScaleRetention`     RetNet retention in its recurrent form, one `linear_scan` per head (Kind.SCAN)
* `gated_scan`                the recurrence s_j = exp(la_j) * s_{j-1} + x_j with a decay per frame, a custom op (Kind.SCAN)
* `selective_scan`, `Mamba`   Mamba's (S6) selective scan and block in their recurrent form, built on `gated_scan` (Kind.SCAN)

Where things live: what an op *does to the time axis* is a handler (`registry/handlers/`), how it is *recomputed on a chunk* is a
recipe (`registry/recipes/builtin.py`), and an op or layer a model *calls* is here. An op of your own goes in your own project and
is registered with `streamization.registry` (see that package's docstring); it needs nothing from this package.

Everything here is re-exported from `streamization`.
"""
from .attention import WindowAttention, window_attention
from .layers import CumulativeLayerNorm, CumulativeMean, ExponentialMovingAverage, SlidingWindowStat
from .gated_scan import GATED_SCAN_OPS, gated_scan
from .linear_scan import LINEAR_SCAN_OPS, linear_scan
from .mamba import Mamba, selective_scan
from .retention import MultiScaleRetention, retention

__all__ = ["CumulativeLayerNorm", "CumulativeMean", "ExponentialMovingAverage", "SlidingWindowStat", "WindowAttention", "window_attention", "MultiScaleRetention", "retention", "linear_scan", "LINEAR_SCAN_OPS",
           "gated_scan", "GATED_SCAN_OPS", "Mamba", "selective_scan"]
