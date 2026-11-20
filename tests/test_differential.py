"""Differential oracle: the offline model, the eager stream and the steady-state graph agree on generated models.

`test_steady.py` compares the steady graph with the eager stream, but only on the zoo; the zoo says
nothing about a model nobody wrote by hand. Here the same three-way check runs on generated models, so
that a case where the steady specialisation (length arithmetic folded to constants, identity narrows
and empty states dropped) differs from the stream shrinks to the smallest model that shows it.
"""
import hypothesis.strategies as st
import torch
from hypothesis import HealthCheck, assume, given, settings
from torch.utils._pytree import tree_flatten

from helpers import long_input, prepare_stream, tolerances
from streamization.runner import SteadyRunner, verify_equivalence
from strategies import assume_not_degenerate, examples
from test_property_fuzz import models


@settings(max_examples=examples(25), deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
@given(models(), st.integers(1, 3))
def test_offline_stream_and_steady_graph_agree(case, hop_multiple):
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
    t, hop = res.time_dim, res.min_hop * hop_multiple
    steady = res.export_steady(hop)
    xx = long_input(xd, t, (steady.warmup_calls + 4) * hop)
    rtol, atol = tolerances(xd)

    # the eager stream equals the offline model on the long input ...
    verify_equivalence(gm, res, xx, hops=[hop], rtol=rtol, atol=atol)
    # ... and the steady graph is the same computation on every call: bit for bit, except that a multi-channel 2D
    # conv may round differently in the last bit. The steady state hands the conv a strided view where the eager
    # graph holds a contiguous copy, and the backend picks another kernel / summation order for it (seen at
    # about 2e-16 relative in float64, so a rounding difference, not a semantic one). Every 1D model, and every
    # zoo model in test_steady.py, is exactly equal.
    exact = not desc.startswith("2d")
    ref, run = res.runner(batch_size=steady.batch_size), SteadyRunner(res, steady)
    for k in range(xx.shape[t] // hop):
        c = xx.narrow(t, k * hop, hop)
        a, b = tree_flatten(ref.feed(c))[0], tree_flatten(run.feed(c))[0]
        assert all(torch.equal(u, v) if exact else torch.allclose(u, v, rtol=1e-12, atol=1e-12) for u, v in zip(a, b)), (hop, k)
    # the whole run, flush included, against the offline model directly
    out = tree_flatten(SteadyRunner(res, steady).run(xx))[0]
    off = tree_flatten(gm(xx))[0]
    assert len(out) == len(off) and all(torch.allclose(u, v, rtol=rtol, atol=atol) for u, v in zip(out, off))
