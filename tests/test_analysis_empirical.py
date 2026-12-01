"""The analysis checked against the model itself, without the streaming runtime.

`analysis.py` claims, per output, that frame j reads input frames [j*S + a, j*S + b], and, per state,
how many frames the stream keeps. Both can be measured:

* Receptive field: back-propagate a random projection of output frame j to the input and collect the
  time steps that receive gradient, over many random inputs. One input is not enough -- a ReLU that is
  dead there, a max pool that ignores a loser, a `-abs(x)` that only ever lowers the value -- but over
  many inputs every step that can matter does, at least once. (A fixed perturbation of one input was
  tried first: it misses `dense_concat`'s outermost tap for the zoo's own example input.) The measured
  set must lie inside the claimed interval (otherwise the stream would lack data it needs); on a model
  with only integer-rate windows its extremes must equal it. A transposed conv or an upsample makes
  the claim a superset (an interval bound, not the dependency set), so only the first holds there.
* State: after the warm-up, the bytes the runner actually holds equal `keeping_bytes`, and no call
  holds more than `keeping_bytes_max`.
"""
import functools
import math

import hypothesis.strategies as st
import pytest
import torch
from hypothesis import HealthCheck, assume, given, settings
from torch.utils._pytree import tree_flatten

from helpers import long_input, prepare_stream
from model_zoo import ZOO, ZooUnavailable
from streamization.temporal import Kind
from strategies import assume_not_degenerate, examples
from test_property_fuzz import models

_DRAWS = 48
_MARGIN = 3


def _plain_entries():
    """Heavy zoo models are included: conftest marks them `slow`, so only the full run pays for them."""
    return [e for e in ZOO if e.expect_error is None and not e.tags & {"pretrained"} and e.hops is None
            and e.length_step is None]


@functools.lru_cache(maxsize=None)
def _prepared(name):
    entry = next(e for e in ZOO if e.name == name)
    torch.manual_seed(0)
    return prepare_stream(entry.build(), entry.example_input(), entry.time_dim, entry.batch_dim,
                          entry.length_step, entry.dtype)


def _time_outputs(res, y):
    """[(flat output index, time dim, OutputInfo)] for the outputs that carry the time axis."""
    flat_td = tree_flatten(res.output_time_dims)[0]
    idx = [i for i, d in enumerate(flat_td) if d is not None]
    return list(zip(idx, [flat_td[i] for i in idx], res.analysis.analysis.output_infos))


class _NotDifferentiable(Exception):
    pass


def measured_reach(gm, x, t, y_ref_flat, out_index, td, j, positions):
    """The steps in `positions` that receive gradient from output `out_index` at frame j, over _DRAWS random inputs."""
    gen = torch.Generator().manual_seed(0)
    scale = x.std().item() or 1.0
    sel = torch.tensor(list(positions))
    hit = set()
    for k in range(_DRAWS):
        # several input scales: a unit whose bias outweighs its weights at scale 1 (a ReLU that stays dead there)
        # opens at a larger one, and a saturating op needs a smaller one
        xi = (scale * 10.0 ** (k % 4 - 1) * torch.randn(x.shape, generator=gen, dtype=x.dtype)).requires_grad_()
        out = tree_flatten(gm(xi))[0][out_index].select(td, j)
        if not out.requires_grad:
            raise _NotDifferentiable("the model detaches its output")
        out.backward(torch.randn(out.shape, generator=gen, dtype=out.dtype))
        g = xi.grad.abs().sum(dim=[d for d in range(x.dim()) if d != t])
        hit.update(sel[g[sel] > 1e-12].tolist())
    return sorted(hit)


def check_reach(gm, res, x, *, tight_ok=True):
    t, L = res.time_dim, x.shape[res.time_dim]
    with torch.no_grad():
        y_ref = tree_flatten(gm(x))[0]
    infos = res.analysis.analysis.infos.values()
    all_integer = (all(i.S.denominator == 1 for i in infos if i.S is not None)
                   and not any(i.spec is not None and i.spec.kind in (Kind.CONVT, Kind.UPSAMPLE) for i in infos))
    checked = 0
    for out_index, td, o in _time_outputs(res, y_ref):
        if o.a == -math.inf or o.b == math.inf:        # an RNN / scan: unbounded reach, nothing to measure
            continue
        n = y_ref[out_index].shape[td]
        j = n // 2
        lo, hi = float(j * o.S + o.a), float(j * o.S + o.b)
        positions = [p for p in range(math.floor(lo) - _MARGIN * int(math.ceil(o.S)), math.ceil(hi) + _MARGIN * int(math.ceil(o.S)) + 1)
                     if 0 <= p < L]
        reach = measured_reach(gm, x, t, y_ref, out_index, td, j, positions)
        if not reach:
            continue
        assert min(reach) >= lo - 1e-9 and max(reach) <= hi + 1e-9, \
            f"output {out_index}, frame {j}: measured reach [{min(reach)}, {max(reach)}] outside the claimed [{lo}, {hi}]"
        if tight_ok and all_integer and lo >= 0 and hi <= L - 1:
            assert (min(reach), max(reach)) == (lo, hi), \
                f"output {out_index}, frame {j}: measured reach [{min(reach)}, {max(reach)}] is inside the claimed [{lo}, {hi}] but not equal"
        checked += 1
    return checked


@pytest.mark.parametrize("entry", _plain_entries(), ids=lambda e: e.name)
def test_claimed_receptive_field_matches_the_measured_one(entry):
    try:
        gm, res, x = _prepared(entry.name)
    except ZooUnavailable as e:
        pytest.skip(str(e))
    try:
        check_reach(gm, res, x)
    except _NotDifferentiable as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("entry", _plain_entries(), ids=lambda e: e.name)
def test_kept_state_matches_the_claimed_size(entry):
    try:
        gm, res, x = _prepared(entry.name)
    except ZooUnavailable as e:
        pytest.skip(str(e))
    _check_state_bytes(res, x)


def _check_state_bytes(res, x):
    t, hop = res.time_dim, res.hop
    rep = res.analysis
    calls = rep.analysis.T_max // hop + 4
    xx = long_input(x, t, calls * hop)
    runner = res.runner()
    seen = []
    for k in range(calls):
        runner.feed(xx.narrow(t, k * hop, hop))
        seen.append(sum(s.numel() * s.element_size() for s in runner.states))
    assert seen[-1] == rep.keeping_bytes, (seen, rep.keeping_bytes)
    assert max(seen) <= rep.keeping_bytes_max, (seen, rep.keeping_bytes_max)


@settings(max_examples=examples(25), deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(models())
def test_generated_models_claimed_reach_and_state(case):
    model, x, time_dim, batch_dim, desc = case
    try:
        with torch.no_grad():
            y = model(x)
    except RuntimeError:
        assume(False)
    td = time_dim % x.dim()
    outs = y if isinstance(y, tuple) else (y,)
    assume(all(o.shape[td] >= 2 for o in outs))
    assume_not_degenerate(outs)
    gm, res, xd = prepare_stream(model, x, time_dim, batch_dim)
    try:
        # soundness only: a generated net can chain several single-channel ReLUs, and the outermost tap then needs
        # every one of them open at once -- too rare to demand that the measurement reaches the claimed edge
        check_reach(gm, res, xd, tight_ok=False)
    except AssertionError as e:
        raise AssertionError(f"{e}\n  model: {desc}") from None
    _check_state_bytes(res, xd)


class _Delays(torch.nn.Module):
    """Shifts and holds that leave the receptive field narrow, then a branch that is `lag` frames later."""

    def __init__(self, layers, lag):
        super().__init__()
        self.layers, self.lag = layers, lag
        self.m = torch.nn.ModuleDict()
        for i, (kind, n) in enumerate(layers):
            if kind == "stride":
                self.m[str(i)] = torch.nn.Conv1d(1, 1, 1, n)
            elif kind == "convt":
                self.m[str(i)] = torch.nn.ConvTranspose1d(1, 1, 3, padding=n)

    def forward(self, x):
        for i, (kind, n) in enumerate(self.layers):
            if kind == "head":
                x = x[..., n:]
            elif kind == "tail":
                x = x[..., :-n]
            else:
                x = self.m[str(i)](x)
        return x[..., :-1] + torch.nn.functional.pad(x[..., :-1 - self.lag], (0, self.lag))


_delay_layers = st.lists(st.one_of(st.tuples(st.sampled_from(["head", "tail", "convt"]), st.integers(1, 110)),
                                   st.tuples(st.just("stride"), st.integers(2, 4))), min_size=1, max_size=3)


@settings(max_examples=examples(25), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_delay_layers, st.integers(1, 9))
def test_generated_delays_are_inside_the_horizon(layers, lag):
    """`models()` crops three frames at most, so its delays never leave the horizon's floor."""
    torch.manual_seed(0)
    x = torch.randn(1, 1, 2400)
    model = _Delays(layers, lag)
    try:
        with torch.no_grad():
            y = model(x)
    except RuntimeError:
        assume(False)
    assume(y.shape[-1] > 4 * lag)          # the branches must be longer than the crops at both probe lengths
    gm, res, xd = prepare_stream(model, x)
    _check_state_bytes(res, xd)
    res.export_steady()
    with torch.no_grad():
        ref = gm(xd)
        for hop in (res.min_hop, xd.shape[-1]):
            out = res.runner().run(xd, hop=hop)
            assert out.shape == ref.shape and torch.allclose(out, ref, rtol=1e-9, atol=1e-10), (layers, lag, hop)
