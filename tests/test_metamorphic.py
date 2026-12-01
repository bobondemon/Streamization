"""Metamorphic properties of the stream: relations between two runs that must hold without knowing the right answer.

* One runner, two chunkings (and an abandoned stream in between): the second run is still the offline
  output. A state that `flush` / `reset` forgets to clear survives into the next run and shows up here.
* One runner, two runs back to back with no explicit `reset()`: `flush` alone must leave the runner clean.
  The abandoned-stream test resets by hand, which would hide a `flush` that forgot to.
* Shift equivariance: prepend P = m * (min_hop) zeros; every output frame whose receptive field lies
  inside the original signal reappears, `P / S` frames later, unchanged (models with a head crop or a
  transposed conv are skipped: padding applied after frames were dropped breaks the premise). It says the stream does not
  depend on how long it has been running, and (for the same reason) that the analysis's left offset `a`
  does not claim less reach than the model has.
"""
import hypothesis.strategies as st
import torch
import torch.nn as nn
from hypothesis import HealthCheck, assume, given, settings
from torch.utils._pytree import tree_flatten

import streamization as sz
from helpers import prepare_stream, tolerances
from streamization.temporal import Kind
from strategies import assume_not_degenerate, chunk_sizes, examples
from test_property_fuzz import models

_SETTINGS = dict(max_examples=examples(30), deadline=None,
                 suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


def _valid(case):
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
    return model, x, time_dim, batch_dim


def _close(a, b, rtol, atol):
    fa, fb = tree_flatten(a)[0], tree_flatten(b)[0]
    return len(fa) == len(fb) and all(u.shape == v.shape and torch.allclose(u, v, rtol=rtol, atol=atol) for u, v in zip(fa, fb))


@settings(**_SETTINGS)
@given(models(), st.data())
def test_a_reused_runner_forgets_the_previous_stream(case, data):
    model, x, time_dim, batch_dim = _valid(case)
    gm, res, xd = prepare_stream(model, x, time_dim, batch_dim)
    rtol, atol = tolerances(xd)
    L, t = xd.shape[res.time_dim], res.time_dim
    with torch.no_grad():
        want = gm(xd)
    runner = res.runner()
    first = runner.run(xd, chunk_sizes=data.draw(chunk_sizes(L, res.min_hop), label="first"))
    # an abandoned stream: some frames fed, no flush, then reset
    k = data.draw(st.integers(0, L), label="abandoned after")
    runner.feed(xd.narrow(t, 0, k))
    runner.reset()
    second = runner.run(xd, chunk_sizes=data.draw(chunk_sizes(L, res.min_hop), label="second"))
    assert _close(first, want, rtol, atol)
    assert _close(second, want, rtol, atol)


@settings(**_SETTINGS)
@given(models(), st.data())
def test_flush_leaves_the_runner_ready_for_the_next_stream(case, data):
    model, x, time_dim, batch_dim = _valid(case)
    gm, res, xd = prepare_stream(model, x, time_dim, batch_dim)
    rtol, atol = tolerances(xd)
    L = xd.shape[res.time_dim]
    with torch.no_grad():
        want = gm(xd)
    runner = res.runner()
    first = runner.run(xd, chunk_sizes=data.draw(chunk_sizes(L, res.min_hop), label="first"))
    # no reset() here: run() ends in flush(), which must clear the states by itself
    second = runner.run(xd, chunk_sizes=data.draw(chunk_sizes(L, res.min_hop), label="second"))
    assert _close(first, want, rtol, atol)
    assert _close(second, want, rtol, atol)


def test_flush_resets_a_conv_runner():
    # a hand-checkable instance of the property above: without the reset in flush, the second run starts
    # with the first run's tail still in the conv's buffer and emits a stale frame (16 11 6 9 ...)
    conv = nn.Conv1d(1, 1, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.fill_(1.0)
    x = torch.arange(1.0, 9.0).reshape(1, 1, 8)
    res = sz.streamize(conv, x, hop=4)
    runner = res.runner()
    want = torch.tensor([3.0, 6, 9, 12, 15, 18, 21, 15]).reshape(1, 1, 8)
    assert torch.equal(runner.run(x, hop=4), want)
    assert torch.equal(runner.run(x, hop=4), want)


@settings(**_SETTINGS)
@given(models(), st.integers(1, 2), st.data())
def test_prepending_zeros_shifts_the_output(case, m, data):
    model, x, time_dim, batch_dim = _valid(case)
    gm, res, xd = prepare_stream(model, x, time_dim, batch_dim)
    infos = res.analysis.analysis.output_infos
    assume(infos and all(o.S.denominator == 1 and o.a > -float("inf") for o in infos))
    # an op that drops leading frames (a head crop, or the `padding` of a transposed conv) followed by a padded conv
    # puts a zero where the prepended signal has data -- the conv pads at the position the drop just emptied --
    # so the frames the analysis calls "inside the signal" differ although its interval is a valid superset
    assume(not any(i.spec is not None and i.spec.kind in (Kind.CROP_HEAD, Kind.CONVT)
                   for i in res.analysis.analysis.infos.values()))
    rtol, atol = tolerances(xd)
    t, H = res.time_dim, res.min_hop
    pad = m * H
    xpad = torch.cat([torch.zeros_like(xd.narrow(t, 0, pad)), xd], dim=t)
    L, Lp = xd.shape[t], xpad.shape[t]
    a = res.runner().run(xd, chunk_sizes=data.draw(chunk_sizes(L, H), label="x chunks"))
    b = res.runner().run(xpad, chunk_sizes=data.draw(chunk_sizes(Lp, H), label="padded chunks"))
    flat_a, flat_b = tree_flatten(a)[0], tree_flatten(b)[0]
    tds = [d for d in tree_flatten(res.output_time_dims)[0] if d is not None]
    for ya, yb, td, o in zip(flat_a, flat_b, tds, infos):
        S, shift = int(o.S), pad // int(o.S)
        first = max(0, -(-int(-o.a) // S))             # first frame whose receptive field starts inside the signal
        if first >= ya.shape[td]:
            continue
        assert yb.shape[td] == ya.shape[td] + shift
        assert torch.allclose(ya.narrow(td, first, ya.shape[td] - first),
                              yb.narrow(td, first + shift, ya.shape[td] - first), rtol=rtol, atol=atol)
