import copy
import random

import pytest
import torch
import torch.fx as fx

from streamization import streamize
from streamization.runner import verify_equivalence


def assert_streams_equal(model, x, time_dim=-1, hops=None, seed=0, rtol=None, atol=None, batch_dim=0, length_step=None,
                         n_random=2, gm=None, dtype=torch.float64):
    """Streamize `model` and check equivalence against offline for a set of hops and random chunkings.

    Pass `gm` when the model needs a custom tracer -- a registered leaf module would be
    traced through by symbolic_trace and never reach its handler.

    The check runs in `dtype` (float64 by default) on a copy of the model. Streaming only changes
    how the sequence is cut, so offline and streamed outputs differ by summation order alone; in
    float64 that is ~1e-15 relative, and the tight default tolerance leaves no room for a real bug
    (a lost state, an off-by-one frame) to hide below it. Pass dtype=None to keep the model's own
    (e.g. a model that hard-codes .float()); rtol/atol then default to float32-sized ones.
    """
    try:
        model = model.eval()
    except NotImplementedError:         # torch.export's ep.module(): already in eval form, and refuses .eval()
        pass
    gm = fx.symbolic_trace(model) if gm is None else gm
    if dtype is not None:
        gm = copy.deepcopy(gm).to(dtype)
        x = x.to(dtype) if x.is_floating_point() else x
    if rtol is None or atol is None:
        d_rtol, d_atol = (1e-9, 1e-10) if x.dtype == torch.float64 else (1e-5, 1e-6)
        rtol, atol = rtol if rtol is not None else d_rtol, atol if atol is not None else d_atol
    res = streamize(gm, x, time_dim, batch_dim=batch_dim, length_step=length_step)
    H = res.min_hop
    L = x.shape[time_dim if time_dim >= 0 else x.dim() + time_dim]
    if hops is None:
        hops = sorted({1, H, 2 * H, H + 1, max(1, L // 3), L})
    worst = verify_equivalence(gm, res, x, hops=hops, rtol=rtol, atol=atol)
    rng = random.Random(seed)
    for _ in range(n_random):
        sizes, rem = [], L
        while rem > 0:
            c = rng.randint(0, min(rem, 3 * H + 2))
            sizes.append(c)
            rem -= c
        worst = max(worst, verify_equivalence(gm, res, x, chunk_sizes=sizes, rtol=rtol, atol=atol))
    return res, worst


@pytest.fixture
def streams_equal():
    return assert_streams_equal


def _registry_digest():
    """A cheap identity of the three dispatch tables, for the leak guard below."""
    from streamization.registry import REGISTRY
    fn, me, mod = REGISTRY.functions, REGISTRY.methods, REGISTRY.modules
    return (tuple(sorted((str(k), id(e.handler)) for k, e in fn.items())),
            tuple(sorted((k, id(e.handler)) for k, e in me.items())),
            tuple((str(e.types), id(e.handler)) for e in mod))


@pytest.fixture(autouse=True)
def _registry_clean():
    """Fail the test that leaks a registration instead of the unrelated one that trips over it.

    register_pointwise / register_handler mutate global tables; without this, a test that
    forgets to undo its registration silently changes every later test in the session.
    """
    before = _registry_digest()
    yield
    assert _registry_digest() == before, "test leaked a registry registration; undo it"


# Zoo models whose tests take about a second or more each (measured with `pytest --durations`).
# Every test parametrized over one of them is marked `slow` so the fast CI subset stays at a few
# minutes; the full suite still runs them.
_SLOW_ZOO = {"dbmif_stream", "dbmif_stream_ema", "dbmif_stream_cumulative",
             "resnet_v1_50", "resnet_v1_101", "resnet_v1_152", "resnet_v1_200",
             "mobilenet_v1", "mobilenet_v1_075", "tasnet_like_separator"}


def pytest_collection_modifyitems(config, items):
    """Mark zoo-parametrized tests: heavy models `slow`, pretrained ones (download on first use) `slow` + `network`."""
    from model_zoo import ZooEntry, by_name
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        for v in callspec.params.values():
            if isinstance(v, str):      # some tests parametrize over zoo names rather than entries
                try:
                    v = by_name(v)
                except KeyError:
                    continue
            if not isinstance(v, ZooEntry):
                continue
            if "pretrained" in v.tags:
                item.add_marker(pytest.mark.slow)
                item.add_marker(pytest.mark.network)
            elif v.name in _SLOW_ZOO:
                item.add_marker(pytest.mark.slow)
