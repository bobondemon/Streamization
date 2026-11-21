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
    """Fused self-attention over time (time on L and S) has no bounded window we can check: refused, naming the node.

    The fused op itself is accepted when no frame attends to another (tests/test_sdpa.py)."""
    import torch.nn.functional as F

    class M(nn.Module):
        def forward(self, x):
            q = x.unsqueeze(1)
            return F.scaled_dot_product_attention(q, q, q, is_causal=causal).squeeze(1)
    with pytest.raises(StreamizationError) as e:
        streamize(torch.fx.symbolic_trace(M()), torch.randn(1, 20, 4), 1, batch_dim=0)
    assert e.value.node


# --- what "streams like offline" cannot see: the module's own meaning (found by mutation testing) --------------------
# A streamed module is compared with the *same* module run offline, so a wrong default, a dropped bias or a window
# argument passed in the wrong place changes both sides alike. These tests compare with a hand-written reference.

def module_reference(m, x):
    """Multi-head windowed attention written out from the module's own parameters."""
    h, d = m.num_heads, m.embed_dim // m.num_heads
    b, t, e = x.shape
    q, k, v = (p(x).reshape(b, t, h, d).transpose(1, 2) for p in (m.q_proj, m.k_proj, m.v_proj))
    y = reference(q, k, v, m.past, m.future).transpose(1, 2).reshape(b, t, e)
    return m.out_proj(y)


@pytest.mark.parametrize("past,future", [(0, 0), (4, 0), (0, 3), (3, 2)])
@pytest.mark.parametrize("heads", [1, 2, 4])
def test_module_equals_a_hand_written_reference(past, future, heads):
    torch.manual_seed(5)
    m = WindowAttention(8, heads, past, future).double()
    x = torch.randn(2, 17, 8, dtype=torch.float64)
    torch.testing.assert_close(m(x), module_reference(m, x))


def test_the_window_defaults_to_causal():
    """`future` defaults to 0, for the function and the module: a frame must not see later frames."""
    torch.manual_seed(6)
    q, k, v = (torch.randn(1, 2, 12, 4, dtype=torch.float64) for _ in range(3))
    torch.testing.assert_close(window_attention(q, k, v, 3), reference(q, k, v, 3, 0))
    m = WindowAttention(4, 2, past=3).double()
    assert m.future == 0
    x = torch.randn(1, 12, 4, dtype=torch.float64)
    y = m(x)
    x2 = x.clone()
    x2[:, 7:] += 1.0                                        # change the future of frame 6 and earlier
    torch.testing.assert_close(m(x2)[:, :7], y[:, :7])


@pytest.mark.parametrize("bias", [True, False])
def test_every_projection_has_a_bias_exactly_when_asked(bias):
    kwargs = {} if bias else {"bias": False}                # the default is True
    m = WindowAttention(4, 2, past=2, **kwargs)
    for p in (m.q_proj, m.k_proj, m.v_proj, m.out_proj):
        assert (p.bias is not None) == bias


@pytest.mark.parametrize("shape", [(9, 4), (2, 9, 4), (2, 3, 9, 4), (2, 3, 2, 9, 4)])
def test_leading_dims_are_free_and_time_is_dim_minus_2(shape):
    torch.manual_seed(7)
    q, k, v = (torch.randn(*shape, dtype=torch.float64) for _ in range(3))
    torch.testing.assert_close(window_attention(q, k, v, 2, 1), reference(q, k, v, 2, 1))


@pytest.mark.parametrize("which", ["past", "future"])
def test_the_error_names_the_offending_argument_and_why(which):
    q = torch.randn(1, 1, 5, 2)
    kwargs = {"past": 2, "future": 0, which: None}
    with pytest.raises(ValueError, match=rf"^{which}=None is an unbounded window: its KV cache grows with the sequence, so it "
                                         r"cannot be streamed in bounded memory; give a finite number of frames$"):
        window_attention(q, q, q, **kwargs)
    kwargs[which] = -1
    with pytest.raises(ValueError, match=rf"^{which} must be a non-negative int number of frames, got -1$"):
        window_attention(q, q, q, **kwargs)


def test_heads_error_message():
    with pytest.raises(ValueError, match="^embed_dim must be divisible by num_heads$"):
        WindowAttention(6, 4, past=2)
