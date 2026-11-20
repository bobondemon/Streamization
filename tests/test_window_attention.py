"""WindowAttention / window_attention: the offline semantics, exact streaming over every window shape, the bounded state, and refusals."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from hypothesis import HealthCheck, given, settings
import hypothesis.strategies as st

from conftest import assert_streams_equal
from helpers import prepare_stream, tolerances
from streamization import StreamizationError, WindowAttention, export_for_streaming, streamize, window_attention
from streamization.runner import verify_equivalence
from strategies import chunk_sizes, examples


def reference(q, k, v, past, future):
    """Textbook masked attention: frame i sees keys i - past .. i + future."""
    t = q.shape[-2]
    i, j = torch.arange(t)[:, None], torch.arange(t)[None, :]
    keep = (j <= i + future) & (j >= i - past)
    s = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
    return torch.softmax(s.masked_fill(~keep, float("-inf")), -1) @ v


@pytest.mark.parametrize("past,future", [(0, 0), (3, 0), (0, 3), (2, 2), (9, 4), (100, 100)])
@pytest.mark.parametrize("length", [1, 2, 7, 30])
def test_window_attention_equals_masked_attention(past, future, length):
    torch.manual_seed(past * 7 + future)
    q, k, v = (torch.randn(2, 3, length, 4, dtype=torch.float64) for _ in range(3))
    torch.testing.assert_close(window_attention(q, k, v, past, future), reference(q, k, v, past, future))


def test_a_window_of_one_frame_attends_to_itself_only():
    q, k, v = (torch.randn(1, 1, 9, 4, dtype=torch.float64) for _ in range(3))
    torch.testing.assert_close(window_attention(q, k, v, 0, 0), v)


@pytest.mark.parametrize("bad", [None, -1, 2.5, True])
@pytest.mark.parametrize("which", ["past", "future"])
def test_an_unbounded_or_invalid_window_is_refused_at_construction(which, bad):
    kwargs = {"past": 2, "future": 0, **{which: bad}}
    q = torch.randn(1, 1, 5, 2)
    with pytest.raises(ValueError, match=which):
        window_attention(q, q, q, **kwargs)
    with pytest.raises(ValueError, match=which):
        WindowAttention(4, 2, **kwargs)


def test_unbounded_message_says_why():
    with pytest.raises(ValueError, match="grows with the sequence"):
        WindowAttention(4, 2, past=None)


def test_embed_dim_must_divide_into_heads():
    with pytest.raises(ValueError, match="divisible"):
        WindowAttention(6, 4, past=2)


@pytest.mark.parametrize("past,future", [(0, 0), (4, 0), (0, 3), (3, 2), (12, 1)])
@pytest.mark.parametrize("heads", [1, 2])
def test_module_streams_exactly(past, future, heads):
    torch.manual_seed(1)
    m = WindowAttention(4, heads, past, future).eval()
    res, err = assert_streams_equal(m, torch.randn(2, 40, 4), time_dim=1)
    assert res.min_hop == 1 and err < 1e-9


@settings(max_examples=examples(40), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.data(), st.integers(0, 6), st.integers(0, 4), st.integers(10, 50), st.integers(0, 2 ** 16))
def test_any_chunking_and_window_matches_offline(data, past, future, length, seed):
    torch.manual_seed(seed)
    gm, res, x = prepare_stream(WindowAttention(4, 2, past, future), torch.randn(2, length, 4), 1, 0)
    rtol, atol = tolerances(x)
    sizes = data.draw(chunk_sizes(length, res.min_hop), label="chunking")
    verify_equivalence(gm, res, x, chunk_sizes=sizes, rtol=rtol, atol=atol)


def test_the_state_is_bounded_by_the_window_not_the_sequence():
    """What makes a window (not plain causal) attention streamable: its cache does not grow with the input."""
    torch.manual_seed(2)
    m = WindowAttention(4, 2, past=5, future=2).eval()
    short = streamize(torch.fx.symbolic_trace(m), torch.randn(1, 30, 4), 1, batch_dim=0)
    long = streamize(torch.fx.symbolic_trace(m), torch.randn(1, 300, 4), 1, batch_dim=0)
    assert [s.max_frames for s in short.state_specs] == [s.max_frames for s in long.state_specs]
    assert max(s.max_frames for s in long.state_specs) <= 5 + 2 + 1


@pytest.mark.parametrize("past,future", [(3, 0), (2, 2)])
def test_exported_module_streams_exactly(past, future):
    torch.manual_seed(3)
    m = WindowAttention(4, 2, past, future).eval()
    x = torch.randn(2, 36, 4)
    gm = export_for_streaming(m, x, 1, 0)
    assert_streams_equal(gm, x, time_dim=1, gm=gm, dtype=None)


def test_a_padding_frame_is_never_attended_to():
    """Zero-padded keys would score 0 and take weight from real keys; the valid mask must keep them out."""
    q = torch.zeros(1, 1, 3, 2, dtype=torch.float64)                   # all scores are 0: weights are uniform over real keys
    k = torch.zeros_like(q)
    v = torch.tensor([[[[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]]]], dtype=torch.float64)
    out = window_attention(q, k, v, past=1, future=1)
    torch.testing.assert_close(out[0, 0, :, 0], torch.tensor([1.5, 7 / 3, 3.0], dtype=torch.float64))   # mean of the real frames


@pytest.mark.parametrize("causal", [True, False])
def test_fused_sdpa_stays_refused(causal):
    """The fused op has no bounded window we can check (is_causal=True means an unbounded cache): refused by name."""
    import torch.nn.functional as F

    class M(nn.Module):
        def forward(self, x):
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, is_causal=causal).squeeze(1)
    with pytest.raises(StreamizationError) as e:
        streamize(torch.fx.symbolic_trace(M()), torch.randn(1, 20, 4), 1, batch_dim=0)
    assert e.value.node
