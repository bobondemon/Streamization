"""Property: a model that cannot be streamed exactly is rejected by name; it is never streamed wrongly.

Every other property test feeds `streamize` a model it should accept. The zoo's `bad_*` entries check that
a handful of hand-written unsupported models are refused. Here a generated chain gets one hostile op
spliced in at a generated position, and `streamize` has exactly two acceptable outcomes:

  * it raises a `StreamizationError` that names a node (the error path), or
  * it returns a stream that equals the offline model under a generated chunking (some "hostile" ops
    are fine, e.g. a first difference, and the tool may legitimately support more over time).

An exception of any other type from inside the tool, or an accepted model whose stream differs, fails.
"""
import hypothesis.strategies as st
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from hypothesis import HealthCheck, assume, event, given, settings

from helpers import prepare_stream, tolerances
from streamization.errors import StreamizationError
from streamization.runner import verify_equivalence
from strategies import assume_not_degenerate, chunk_sizes, examples
from test_property_fuzz import _build_layer, layer_specs


class Fn(nn.Module):
    """A named function of the input, so fx traces it as one call_function and the failure message says which."""

    def __init__(self, name, fn):
        super().__init__()
        self.name, self.fn = name, fn

    def forward(self, x):
        return self.fn(x)

    def extra_repr(self):
        return self.name


class BiGRU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.GRU(c, c, batch_first=True, bidirectional=True)

    def forward(self, x):
        y, _ = self.g(x.transpose(1, 2))
        return y[..., : x.shape[1]].transpose(1, 2)


def _attention(x, causal=False):
    a = x.transpose(1, 2) @ x                          # (B, T, T): every frame against every frame
    if causal:
        a = a.masked_fill(torch.triu(torch.ones_like(a), 1) > 0, -1e9)
    return x @ torch.softmax(a, -1).transpose(1, 2)


def _window_attention(x, past, future):
    from streamization import window_attention
    q = x.transpose(1, 2).unsqueeze(1)                 # (B, 1, T, C)
    return window_attention(q, q, q * 0.5, past, future).squeeze(1).transpose(1, 2)


def _retention(x, parallel):
    from streamization import retention
    q = x.transpose(1, 2).unsqueeze(1)                 # (B, 1, T, C)
    if not parallel:                                   # the recurrent form: one linear_scan, exact
        return retention(q, q, q, [0.9]).squeeze(1).transpose(1, 2)
    i = torch.arange(x.shape[-1])                      # the parallel form: a T x T decay matrix
    d = (i[:, None] - i[None, :]).clamp(min=0).to(x.dtype)
    return (((q @ q.transpose(-1, -2)) * torch.where(i[:, None] >= i[None, :], 0.9 ** d, 0.0)) @ q).squeeze(1).transpose(1, 2)


def _gated_scan(x, lagged):
    from streamization import gated_scan
    g = F.avg_pool1d(x, 3, 1, 1) if lagged else x     # lagged: the decay sees one frame ahead, so x must wait for it
    return gated_scan(x, -F.softplus(g), -1)


def _sdpa(x, causal):
    q = x.transpose(1, 2).unsqueeze(1)                 # (B, 1, T, C): one head, T queries and T keys of width C
    return F.scaled_dot_product_attention(q, q, q, is_causal=causal).squeeze(1).transpose(1, 2)


# name -> function of x (B, C, T). Hostile for one of: it reads the whole sequence, reads the future
# through the time axis in a way the analysis cannot bound, depends on the length, or is simply not known.
_HOSTILE = {
    "mean_over_time": lambda x: x - x.mean(-1, keepdim=True),
    "std_over_time": lambda x: x / (x.std(-1, keepdim=True) + 1.0),
    "sum_broadcast": lambda x: x * x.sum(-1, keepdim=True),
    "softmax_over_time": lambda x: torch.softmax(x, -1),
    "layernorm_over_time": lambda x: F.layer_norm(x, x.shape[-1:]),
    "adaptive_pool": lambda x: x + F.adaptive_avg_pool1d(x, 1),
    "flip": lambda x: torch.flip(x, [-1]),
    "roll": lambda x: torch.roll(x, 1, -1),
    "sort": lambda x: torch.sort(x, -1).values,
    "cummax": lambda x: torch.cummax(x, -1).values,
    "reflect_pad": lambda x: F.pad(x, (2, 2), mode="reflect"),
    "replicate_pad": lambda x: F.pad(x, (2, 0), mode="replicate"),
    "circular_pad": lambda x: F.pad(x, (1, 1), mode="circular"),
    "dynamic_slice": lambda x: x[..., : x.shape[-1] // 2],
    "positional_arange": lambda x: x * (torch.arange(x.shape[-1]) / x.shape[-1]),
    "linear_interpolation": lambda x: F.interpolate(x, scale_factor=2, mode="linear"),
    "fractional_upsample": lambda x: F.interpolate(x, scale_factor=1.5),
    "ceil_mode_pool": lambda x: F.max_pool1d(x, 3, ceil_mode=True),
    "strided_slice": lambda x: x[..., ::2],
    "inner_slice": lambda x: x[..., 2:-2],
    "cat_along_time": lambda x: torch.cat([x, x], -1),
    "einsum_over_time": lambda x: x * torch.einsum("bct->bc", x).unsqueeze(-1),
    # fused attention. `attention` / `causal_attention` below are built from primitives (a matmul of two
    # time-bearing operands is a T x T tensor); `sdpa_full` reads the whole sequence and `sdpa_causal` keeps an
    # unbounded KV cache. All four stay refused: only a
    # bounded window is supported, so those entries are regression guards against accepting them by mistake.
    # a *bounded* window is what is supported: these must stream exactly (windowed attention)
    "window_attention": lambda x: _window_attention(x, 3, 2),
    "window_attention_causal": lambda x: _window_attention(x, 5, 0),
    "sdpa_full": lambda x: _sdpa(x, causal=False),
    "retention": lambda x: _retention(x, parallel=False),
    "retention_parallel": lambda x: _retention(x, parallel=True),
    "split_channels": lambda x: x * x.split(1, 1)[0],
    "unbind_channels": lambda x: x + x.unbind(1)[-1].unsqueeze(1),
    "chunk_over_time": lambda x: x.chunk(2, -1)[0],
    "length_slice": lambda x: F.pad(x, (1, 2))[..., : x.shape[-1]],        # cut back to the input length: a constant crop
    "length_slice_resampled": lambda x: x[..., : F.interpolate(F.avg_pool1d(x, 2), scale_factor=2).shape[-1]],  # crop T % 2
    "gated_scan": lambda x: _gated_scan(x, lagged=False),
    "gated_scan_lagged_decay": lambda x: _gated_scan(x, lagged=True),
    "sdpa_causal": lambda x: _sdpa(x, causal=True),
    "attention": _attention,
    "causal_attention": lambda x: _attention(x, causal=True),
    # the tool may support these, now or later; the property then requires them to be exact
    "first_difference": lambda x: x[..., 1:] - x[..., :-1],
    "cumsum": lambda x: torch.cumsum(x, -1),
}


@st.composite
def hostile_models(draw):
    """(model, x, description): a generated (B, C, T) chain with one hostile op spliced in."""
    c, b, length = draw(st.integers(1, 3)), draw(st.integers(1, 2)), draw(st.integers(30, 100))
    kind = draw(st.sampled_from(sorted(_HOSTILE) + ["bidirectional_gru", "linear_over_time"]))
    layers = draw(layer_specs("1d"))
    torch.manual_seed(draw(st.integers(0, 2 ** 16)))
    mods = [_build_layer(sp, c, "1d") for sp in layers]
    if kind == "bidirectional_gru":
        hostile = BiGRU(c)
    elif kind == "linear_over_time":                   # fixed in_features = the example length: only valid first
        hostile = nn.Linear(length, length)
        at = 0
    else:
        hostile = Fn(kind, _HOSTILE[kind])
    at = 0 if kind == "linear_over_time" else draw(st.integers(0, len(mods)))
    mods.insert(at, hostile)
    return nn.Sequential(*mods).eval(), torch.randn(b, c, length), f"{kind} at {at} in {layers} c={c} b={b} L={length}"


def check_rejected_or_exact(model, x, desc, draw_sizes):
    """The property for one model; `draw_sizes(length, hop)` supplies the chunking if it is accepted."""
    try:
        with torch.no_grad():
            y = model(x)
    except RuntimeError:                               # shapes that do not fit (a kernel longer than the signal, ...)
        assume(False)
    assume(y.shape[-1] >= 2)
    assume_not_degenerate([y])
    try:
        gm, res, xd = prepare_stream(model, x, -1, 0)
    except StreamizationError as e:
        assert getattr(e, "node", None), f"the error does not name a node: {e!r}\n  model: {desc}"
        event(f"{desc.split(' at ')[0]}: rejected ({type(e).__name__})")
        return
    except Exception as e:                             # noqa: BLE001 -- the point is to catch every other type
        raise AssertionError(f"streamize raised {type(e).__name__}, not a StreamizationError: {e}\n  model: {desc}") from e
    event(f"{desc.split(' at ')[0]}: accepted")
    rtol, atol = tolerances(xd)
    try:
        verify_equivalence(gm, res, xd, chunk_sizes=draw_sizes(xd.shape[-1], res.min_hop), rtol=rtol, atol=atol)
    except AssertionError as e:
        raise AssertionError(f"accepted by streamize but the stream is wrong: {e}\n  model: {desc}") from e


@settings(max_examples=examples(150), deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large, HealthCheck.filter_too_much])
@given(hostile_models(), st.data())
def test_hostile_model_is_rejected_by_name_or_streams_exactly(case, data):
    model, x, desc = case
    check_rejected_or_exact(model, x, desc, lambda length, hop: data.draw(chunk_sizes(length, hop), label="chunking"))


def test_the_property_catches_an_op_that_is_wrongly_accepted(monkeypatch):
    """Meta-test: if the tool let `flip` through as a pointwise op, the property above must fail on it."""
    import sys

    from streamization.registry import register_pointwise, scoped
    me = sys.modules[__name__]                         # assume / event only exist inside a @given: make them plain checks here
    monkeypatch.setattr(me, "event", lambda *_: None)
    monkeypatch.setattr(me, "assume", lambda ok: None if ok else pytest.fail("example discarded"))
    monkeypatch.setattr(me, "assume_not_degenerate", lambda outs: None)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv1d(2, 2, 3, padding=1), Fn("flip", _HOSTILE["flip"]), nn.ReLU()).eval()
    x = torch.randn(1, 2, 60)
    with scoped():
        register_pointwise(torch.flip)
        with pytest.raises(AssertionError, match="stream is wrong"):
            check_rejected_or_exact(model, x, "flip at 1", lambda length, hop: [length // 2, length - length // 2])
    # and with the registry restored it is rejected again, by name
    check_rejected_or_exact(model, x, "flip at 1", lambda length, hop: [length])
