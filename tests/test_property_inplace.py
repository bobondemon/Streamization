"""Property: a program of writes, views and aliases streams like the untouched model, or is refused.

The silent failure is the third outcome -- an answer that differs -- so refusing always passes here; that the ordinary
patterns are *not* refused is pinned in tests/test_inplace.py.
"""
from __future__ import annotations

import copy

import hypothesis.strategies as st
import torch
import torch.nn as nn
from hypothesis import given, settings
from torch import fx

from streamization import UnsupportedOpError, streamize
from strategies import chunk_sizes, examples

C, T = 4, 13


def _write_channels(m, a, b):
    a[:, :2].mul_(1.5)


def _write_transposed(m, a, b):
    a.transpose(1, 2).add_(0.3)


OPS = {
    "conv": lambda m, a, b: m.conv(a),
    "cumsum": lambda m, a, b: torch.cumsum(a, 2),
    "add": lambda m, a, b: a + b,
    "clone": lambda m, a, b: a.clone(),
    "view": lambda m, a, b: a[:],
    "detach": lambda m, a, b: a.detach(),
    "same": lambda m, a, b: a.contiguous(),
    "recombine": lambda m, a, b: torch.cat([a[:, :2], b[:, 2:]], 1),
    "returns": lambda m, a, b: a.add_(b * 0.3),
}
STATEMENTS = {
    "add_": lambda m, a, b: a.add_(0.7),
    "add_other": lambda m, a, b: a.add_(b, alpha=0.5),
    "relu_": lambda m, a, b: torch.relu_(a),
    "module": lambda m, a, b: m.act(a),
    "out": lambda m, a, b: torch.mul(a, 1.2, out=a),
    "channels": _write_channels,
    "transposed": _write_transposed,
}
STEP = st.tuples(st.sampled_from(sorted(OPS) + sorted(STATEMENTS)), st.integers(0, 4), st.integers(0, 4))


class Program(nn.Module):
    def __init__(self, steps, also):
        super().__init__()
        self.steps, self.also = steps, also
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.act = nn.LeakyReLU(0.4, inplace=True)

    def forward(self, x):
        values = [x, x * 1.1]
        for name, i, j in self.steps:
            a, b = values[i % len(values)], values[j % len(values)]
            if name in OPS:
                values.append(OPS[name](self, a, b))
            else:
                STATEMENTS[name](self, a, b)
        return values[-1] + values[self.also % len(values)]


@settings(max_examples=examples(150), deadline=None)
@given(steps=st.lists(STEP, min_size=1, max_size=6), also=st.integers(0, 6), traced=st.booleans(), data=st.data())
def test_writes_and_aliases_stream_exactly_or_are_refused(steps, also, traced, data):
    torch.manual_seed(0)
    model = Program(steps, also).double().eval()
    x = torch.randn(2, C, T, dtype=torch.float64)
    with torch.no_grad():
        want = copy.deepcopy(model)(x.clone())
        before = x.clone()
        try:
            res = streamize(fx.symbolic_trace(model) if traced else model, x)
        except UnsupportedOpError as e:
            assert "in place" in e.reason        # the programs hold nothing else that is unsupported
            return
        got = res.runner().run(x, chunk_sizes=data.draw(chunk_sizes(T, res.min_hop)))
    assert torch.equal(x, before)
    assert got.shape == want.shape and torch.allclose(got, want, rtol=1e-9, atol=1e-10)
