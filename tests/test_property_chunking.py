"""Property: for any chunking, the concatenated stream equals the offline output.

`assert_streams_equal` checks a handful of fixed hops and two seeded random chunkings per model.
Here the chunking itself is generated, so the edge cases (empty chunks, a chunk just under /
over the minimal hop, a chunk that spans the whole input, an empty chunk after the last frame)
are explored on purpose and a failure shrinks to the smallest chunk list that reproduces it.
"""
import functools

import pytest
import torch
from hypothesis import HealthCheck, given, settings

from helpers import prepare_stream, tolerances
from model_zoo import ZOO, ZooUnavailable
from streamization.runner import verify_equivalence
from strategies import chunk_sizes, examples

_SKIP_TAGS = {"pretrained"}
_ENTRIES = [e for e in ZOO if e.expect_error is None and not e.tags & _SKIP_TAGS and e.hops is None]


@functools.lru_cache(maxsize=None)
def _prepared(name):
    """(gm, StreamizeResult, x) in the entry's check dtype, built once per entry."""
    entry = next(e for e in ZOO if e.name == name)
    torch.manual_seed(0)
    gm, res, x = prepare_stream(entry.build(), entry.example_input(), entry.time_dim, entry.batch_dim,
                                entry.length_step, entry.dtype)
    return gm, res, x


def _time_length(res, x):
    return x.shape[res.time_dim % x.dim()]


@pytest.mark.parametrize("name", [e.name for e in _ENTRIES])
def test_any_chunking_matches_offline(name):
    try:
        gm, res, x = _prepared(name)
    except ZooUnavailable as e:
        pytest.skip(str(e))
    rtol, atol = tolerances(x)

    @settings(max_examples=examples(12), deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(chunk_sizes(_time_length(res, x), res.min_hop))
    def check(sizes):
        verify_equivalence(gm, res, x, chunk_sizes=sizes, rtol=rtol, atol=atol)

    check()
