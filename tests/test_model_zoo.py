import pytest
import torch
import torch.fx as fx

from conftest import assert_streams_equal
from model_zoo import ZOO, ZooUnavailable
from streamization import streamize


@pytest.mark.parametrize("entry", [e for e in ZOO if e.expect_error is None], ids=lambda e: e.name)
def test_zoo_model_streams_exactly(entry):
    torch.manual_seed(0)
    try:
        m = entry.build()
    except ZooUnavailable as e:
        pytest.skip(str(e))
    x = entry.example_input()
    res, err = assert_streams_equal(m, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                    length_step=entry.length_step, n_random=1 if entry.hops else 2, dtype=entry.dtype)
    assert err < 1e-4, err


@pytest.mark.parametrize("entry", [e for e in ZOO if e.expect_error is not None], ids=lambda e: e.name)
def test_zoo_model_errors(entry):
    m = entry.build()
    with pytest.raises(entry.expect_error):
        streamize(fx.symbolic_trace(m), entry.example_input(), entry.time_dim, batch_dim=entry.batch_dim, length_step=entry.length_step)
