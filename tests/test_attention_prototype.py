"""A pure-torch reference for streaming attention: the algebra the future `Kind.ATTN` must implement.

Nothing here touches streamization. It pins down, before any library code exists, the claims the design in
PLAN.md ("P2 item 10") rests on, so that the implementation can be checked against a reference that is already
known to be exact:

* the KV cache starts *empty* and grows to the window, rather than being zero-filled like a FIFO: a zero key still
  gets softmax weight, so a zero-initialised cache is wrong (the last test shows it);
* a banded mask (`past` frames back, `future` frames ahead) makes the output frame j depend on the finite span
  [j - past, j + future]: the receptive field is `a = -past, b = future` exactly like a WINDOW op, so a lookahead
  of `future` frames is answered `future` frames late and the flush answers the rest with the keys that exist;
* `past=None` (plain causal attention) is exact too, but the state is unbounded: it needs a declared maximum.
"""
from __future__ import annotations

import pytest
import torch
from hypothesis import HealthCheck, given, settings
import hypothesis.strategies as st

from strategies import chunk_sizes, examples

H, D = 2, 4


def offline(q, k, v, past, future):
    """q, k, v: [B, H, T, D]. Frame i attends to keys j with i - past <= j <= i + future (past=None: unbounded)."""
    t = q.shape[2]
    i, j = torch.arange(t)[:, None], torch.arange(t)[None, :]
    keep = (j <= i + future) & ((j >= i - past) if past is not None else torch.ones(t, t, dtype=torch.bool))
    s = (q @ k.transpose(-1, -2)) / D ** 0.5
    return torch.softmax(s.masked_fill(~keep, float("-inf")), -1) @ v


class StreamingAttention:
    """Chunk-by-chunk attention. State: the keys / values still needed, the queries still waiting for lookahead."""

    def __init__(self, past, future, zero_init=False):
        self.past, self.future = past, future
        self.k = self.v = self.q = None
        self.first = 0                 # absolute index of the first cached key
        self.done = 0                  # absolute index of the first query not answered yet
        self.total = 0
        self.zero_init = zero_init

    def _answer(self, upto):
        """Answer queries done .. upto-1 from the keys cached now."""
        if upto <= self.done:
            return self.q[:, :, :0]
        n = upto - self.done
        qs = self.q[:, :, :n]
        i = torch.arange(self.done, upto)[:, None]
        j = torch.arange(self.first, self.first + self.k.shape[2])[None, :]
        keep = (j <= i + self.future) & (torch.ones_like(j, dtype=torch.bool) if self.zero_init else j >= 0)
        if self.past is not None:
            keep &= j >= i - self.past
        s = (qs @ self.k.transpose(-1, -2)) / D ** 0.5
        out = torch.softmax(s.masked_fill(~keep, float("-inf")), -1) @ self.v
        self.q = self.q[:, :, n:]
        self.done = upto
        return out

    def _trim(self):
        if self.past is not None:
            drop = min(max(self.done - self.past - self.first, 0), self.k.shape[2])
            self.k, self.v, self.first = self.k[:, :, drop:], self.v[:, :, drop:], self.first + drop

    def feed(self, q, k, v):
        if self.k is None:
            empty = q[:, :, :0]
            self.k, self.v, self.q = empty, empty, empty
            if self.zero_init and self.past:                  # the FIFO habit: pad the history with zero frames
                z = torch.zeros(q.shape[0], H, self.past, D, dtype=q.dtype)
                self.k, self.v, self.first = z, z.clone(), -self.past
        self.k, self.v, self.q = (torch.cat([self.k, k], 2), torch.cat([self.v, v], 2), torch.cat([self.q, q], 2))
        self.total += q.shape[2]
        out = self._answer(max(self.total - self.future, self.done))     # a query waits for `future` later keys
        self._trim()
        return out

    def flush(self):
        out = self._answer(self.total)                        # no more keys will come: answer with what exists
        self._trim()
        return out


def run(q, k, v, sizes, past, future, **kw):
    s, outs, pos = StreamingAttention(past, future, **kw), [], 0
    for n in sizes:
        outs.append(s.feed(q[:, :, pos:pos + n], k[:, :, pos:pos + n], v[:, :, pos:pos + n]))
        pos += n
    outs.append(s.flush())
    return torch.cat(outs, 2), s


@settings(max_examples=examples(150), deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.data(), st.integers(1, 40), st.sampled_from([None, 0, 1, 3, 7]), st.integers(0, 4), st.integers(0, 2 ** 16))
def test_streamed_attention_equals_masked_offline_attention(data, length, past, future, seed):
    torch.manual_seed(seed)
    q, k, v = (torch.randn(2, H, length, D, dtype=torch.float64) for _ in range(3))
    sizes = data.draw(chunk_sizes(length, max(future, 1)), label="chunking")
    got, s = run(q, k, v, sizes, past, future)
    torch.testing.assert_close(got, offline(q, k, v, past, future), rtol=1e-9, atol=1e-10)
    if past is not None:                                          # the state is bounded by the window
        assert s.k.shape[2] <= past + max(sizes + [1]) + future


def test_the_cache_is_bounded_by_the_window_not_by_the_length():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, H, 400, D, dtype=torch.float64) for _ in range(3))
    _, s = run(q, k, v, [10] * 40, past=15, future=2)
    assert s.k.shape[2] <= 15 + 10 + 2


def test_a_zero_initialised_cache_is_wrong():
    """Why the KV state must start empty and grow: a zero key scores 0 and so takes softmax weight from real keys."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, H, 12, D, dtype=torch.float64) for _ in range(3))
    got, _ = run(q, k, v, [4, 4, 4], past=3, future=0, zero_init=True)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(got, offline(q, k, v, 3, 0), rtol=1e-9, atol=1e-10)
