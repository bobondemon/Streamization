"""Absolute positions: `arange(T)` and `table[:T]` rewritten into an int64 frame counter, and the lookup handlers.

The zoo entries (`model_zoo/positions.py`) run through the generic fx / export / PT2E / steady tests; this file
covers what those cannot: integer token inputs, a counter past 2**24 frames, what the rewrite leaves alone, and
the refusals.
"""
from __future__ import annotations

import copy
import random

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, export_for_streaming, streamize
from streamization.positions import positions_as_frame_index
from streamization.runner import StreamRunner


def _cumsum_states(res):
    return [s for s in res.state_specs if "cumsum" in s.name]


def _stream(res, x, sizes):
    r = StreamRunner(res)
    outs, pos = [], 0
    for c in sizes:
        outs.append(r.feed(x.narrow(1, pos, c)))
        pos += c
    outs.append(r.flush())
    return torch.cat([o for o in outs], dim=-1)


def test_token_ids_with_a_position_table_stream_exactly():
    """Integer token ids in: Embedding(ids) + pe[:T], then a causal conv."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(16, 8)
            self.pe = nn.Parameter(torch.randn(256, 8))
            self.conv = nn.Conv1d(8, 8, 3)

        def forward(self, ids):
            h = self.tok(ids) + self.pe[: ids.size(1)]
            return self.conv(F.pad(h.transpose(1, 2), (2, 0)))

    torch.manual_seed(0)
    m = M().double().eval()
    ids = torch.randint(0, 16, (2, 60))
    res = streamize(fx.symbolic_trace(m), ids[:, :20], time_dim=1)
    ref = m(ids)
    rng = random.Random(0)
    for _ in range(4):
        sizes, rem = [], 60
        while rem:
            sizes.append(rng.randint(0, min(rem, 7)))
            rem -= sizes[-1]
        torch.testing.assert_close(_stream(res, ids, sizes), ref, rtol=1e-12, atol=1e-12)
    assert [s.dtype for s in _cumsum_states(res)] == [torch.int64]


def test_counter_is_exact_past_float32_integers():
    """The counter is int64, so a float32 position stays the offline arange's value past 2**24 frames (a float32
    running count would stop at 16777216). The state is set as if 2**24 - 3 frames had already been streamed."""
    class M(nn.Module):
        def forward(self, x):
            return x + torch.arange(x.size(1), dtype=torch.float32)[:, None]

    x = torch.zeros(1, 8, 1)
    res = streamize(fx.symbolic_trace(M()), x, time_dim=1)
    (acc,) = _cumsum_states(res)
    r = StreamRunner(res)
    n0 = 2 ** 24 - 3
    i = [s.name for s in res.state_specs].index(acc.name)
    r.states[i] = torch.full_like(r.states[i], n0)
    y = torch.cat([r.feed(x), r.feed(x)], dim=1)
    expect = torch.arange(n0 + 16, dtype=torch.float32)[n0:]
    assert torch.equal(y[0, :, 0], expect)


def test_one_counter_per_tensor():
    """Two aranges over the same length share one counter."""
    class M(nn.Module):
        def forward(self, x):
            T = x.size(1)
            return x * torch.arange(T, dtype=x.dtype)[:, None] + torch.arange(x.size(1))[:, None]

    res, _ = assert_streams_equal(M(), torch.randn(2, 30, 3), time_dim=1)
    (acc,) = _cumsum_states(res)
    assert acc.dtype == torch.int64 and acc.init_value == 0


def test_arange_over_another_dim_is_left_alone():
    """arange over a dim that is not time is a constant: nothing to rewrite, the graph is returned as it is."""
    class M(nn.Module):
        def forward(self, x):
            return x + torch.arange(x.size(-1), dtype=x.dtype)

    gm = fx.symbolic_trace(M())
    x = torch.randn(2, 30, 4)
    out = positions_as_frame_index(gm, x, time_dim=1)
    assert out is gm
    res, _ = assert_streams_equal(M(), x, time_dim=1)
    assert not _cumsum_states(res)


def test_no_candidate_returns_the_same_graph():
    gm = fx.symbolic_trace(nn.Sequential(nn.Conv1d(2, 2, 3)))
    assert positions_as_frame_index(gm, torch.randn(1, 2, 20)) is gm


def test_stream_past_the_table_fails_like_the_offline_model():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.randn(1, 32, 3))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    m = M().eval()
    res = streamize(fx.symbolic_trace(m), torch.randn(1, 10, 3), time_dim=1)
    r = StreamRunner(res)
    r.feed(torch.randn(1, 30, 3))
    with pytest.raises((IndexError, RuntimeError)):
        r.feed(torch.randn(1, 5, 3))
    with pytest.raises(RuntimeError):
        m(torch.randn(1, 35, 3))


def test_rows_of_a_folded_time_axis_are_not_positions():
    """arange over (B*T) rows, time folded into the batch dim: not a frame index, refused as before."""
    class M(nn.Module):
        def forward(self, x):
            B, T, C = x.shape
            rows = x.reshape(B * T, C)
            return (rows + torch.arange(rows.size(0), dtype=x.dtype)[:, None]).reshape(B, T, C)

    with pytest.raises(UnsupportedOpError, match="dynamic time length"):
        streamize(fx.symbolic_trace(M()), torch.randn(2, 20, 3), time_dim=1)


@pytest.mark.parametrize("build,match", [
    (lambda: _Fn(lambda x: torch.index_select(x, 1, torch.arange(x.size(1)))), "time-bearing table"),
    (lambda: _Fn(lambda x: x + torch.outer(torch.arange(x.size(1), dtype=x.dtype),
                                           torch.arange(x.size(1), dtype=x.dtype)).sum(-1, keepdim=True)),
     "two time-bearing vectors"),
    (lambda: _EmbMaxNorm(), "max_norm"),
])
def test_lookup_refusals(build, match):
    with pytest.raises(UnsupportedOpError, match=match):
        streamize(fx.symbolic_trace(build()), torch.randn(2, 20, 3), time_dim=1)


class _Fn(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


class _EmbMaxNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(64, 3, max_norm=1.0)

    def forward(self, x):
        return x + self.e(torch.arange(x.size(1)))


# ---- each of these once streamed wrongly, or was refused, without an error from the zoo tests -----------------


@pytest.mark.parametrize("traced", [False, True])
def test_an_index_written_in_place_streams_exactly(traced):
    """`inplace.py` makes the write data flow; another reader of the same count must not see it."""
    def f(x):
        a, b = torch.arange(x.size(1)), torch.arange(x.size(1))
        a.add_(1)
        return x * a[:, None] + b[:, None]

    assert_streams_equal(_Fn(f), torch.randn(2, 30, 3), time_dim=1, gm=fx.symbolic_trace(_Fn(f)) if traced else None)


@pytest.mark.parametrize("view", [lambda a: a[:, None], lambda a: a.view(-1, 1)])
def test_an_index_written_through_a_view_is_refused(view):
    def f(x):
        a = torch.arange(x.size(1))
        view(a).add_(1)
        return x + a[:, None]

    with pytest.raises(UnsupportedOpError, match="afterwards through another tensor"):
        streamize(fx.symbolic_trace(_Fn(f)), torch.randn(2, 20, 3), time_dim=1)


def test_a_table_slice_written_in_place_is_refused():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.randn(64, 3))

        def forward(self, x):
            p = self.pe[: x.size(1)]
            p.mul_(2)
            return x + p

    with pytest.raises(UnsupportedOpError, match="module state"):
        streamize(fx.symbolic_trace(M()), torch.randn(2, 20, 3), time_dim=1)


def test_an_exported_write_into_the_table_is_not_lost_in_a_copy():
    """Nobody reads this write, so `inplace.py` keeps it on the buffer; `index_select` would redirect it to a copy."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("pe", torch.randn(128, 3))

        def forward(self, x):
            self.pe[: x.size(1)].add_(1)
            return x

    x = torch.randn(2, 20, 3)
    with pytest.raises(UnsupportedOpError, match="dynamic time length"):
        streamize(export_for_streaming(M(), x, time_dim=1), x, time_dim=1)


@pytest.mark.parametrize("buffer", [False, True])
def test_the_stream_follows_an_update_of_the_table(buffer):
    """The rewrite reads the table itself, not a snapshot: `load_state_dict` after streamize() reaches the stream."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            pe = torch.randn(128, 3)
            self.register_buffer("pe", pe) if buffer else setattr(self, "pe", nn.Parameter(pe))

        def forward(self, x):
            return x + self.pe[: x.size(1)]

    m, x = M(), torch.randn(2, 20, 3)
    # fx cannot slice a buffer by a traced length: export
    res = streamize(export_for_streaming(m, x, time_dim=1) if buffer else fx.symbolic_trace(m), x, time_dim=1)
    m.load_state_dict({"pe": torch.randn(128, 3)})
    torch.testing.assert_close(res.runner().run(x, hop=3), m(x))


def test_another_batch_size_shares_the_counter():
    m = _Fn(lambda x: x + torch.arange(x.size(1))[:, None])
    res = streamize(fx.symbolic_trace(m), torch.randn(2, 20, 3), time_dim=1)
    x = torch.randn(5, 27, 3)
    torch.testing.assert_close(res.runner(batch_size=5).run(x, hop=4), m(x))


@pytest.mark.parametrize("args", [(0.0,), (0,)])
@pytest.mark.parametrize("step", [(), (1.0,)])
def test_arange_keeps_its_dtype(args, step):
    m, x = _Fn(lambda x: torch.arange(*args, x.size(1), *step)[:, None] + x.long()), torch.randn(2, 21, 3)
    y = streamize(fx.symbolic_trace(m), x, time_dim=1).runner().run(x, hop=4)
    ref = m(x)
    assert y.dtype == ref.dtype and torch.equal(y, ref)


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("length", [lambda T: T // 2 * 2, lambda T: T - T % 4])
def test_a_length_that_only_agrees_at_the_probes_is_not_the_time_length(export, length):
    m, x = _Fn(lambda x: torch.arange(length(x.size(1)))[:, None] * 1.0), torch.randn(2, 20, 3)
    gm = export_for_streaming(m, x, time_dim=1) if export else fx.symbolic_trace(m)
    with pytest.raises(UnsupportedOpError, match="dynamic time length"):
        streamize(gm, x, time_dim=1)


@pytest.mark.parametrize("L", [40, 41, 43, 46])
def test_exported_length_of_an_intermediate_is_matched_symbolically(L):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(3, 3, 4, stride=2)

        def forward(self, x):
            y = self.c(x.transpose(1, 2))
            return (y + torch.arange(y.shape[-1])).transpose(1, 2)

    m = M().eval()
    res = streamize(export_for_streaming(copy.deepcopy(m), torch.randn(2, 40, 3), time_dim=1),
                    torch.randn(2, 40, 3), time_dim=1)
    x = torch.randn(2, L, 3)
    torch.testing.assert_close(res.runner().run(x, hop=res.min_hop), m(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ellipsis", [False, True])
def test_table_slices_up_to_twice_the_example(ellipsis):
    """`pe[..., :T, :]`, and a table that covers the analysis' probe (2L) but no more."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.randn(1, 60, 3))

        def forward(self, x):
            return x + (self.pe[..., : x.size(1), :] if ellipsis else self.pe[:, : x.size(1)])

    assert_streams_equal(M(), torch.randn(2, 30, 3), time_dim=1)


def test_probes_leave_buffers_as_they_were():
    root = nn.Module()
    root.register_buffer("n", torch.zeros(()))
    g = fx.Graph()
    x = g.placeholder("x")
    g.call_method("add_", (g.get_attr("n"), 1))
    i = g.call_function(torch.arange, (g.call_method("size", (x, 1)),))
    g.output(g.call_function(torch.add, (x, g.call_method("unsqueeze", (i, 1)))))
    gm = fx.GraphModule(root, g)
    out = positions_as_frame_index(gm, torch.randn(2, 20, 3), time_dim=1)
    assert out is not gm and out.n.item() == 0 and gm.n.item() == 0


def test_positions_do_not_make_the_receptive_field_unbounded():
    plain = _Fn(lambda x: F.avg_pool1d(x.transpose(1, 2), 3, 1).transpose(1, 2))
    placed = _Fn(lambda x: F.avg_pool1d((x + torch.arange(x.size(1))[:, None]).transpose(1, 2), 3, 1).transpose(1, 2))
    x = torch.randn(2, 20, 3)
    a, b = (streamize(fx.symbolic_trace(m), x, time_dim=1).analysis for m in (plain, placed))
    assert (b.receptive_field, b.lookahead) == (a.receptive_field, a.lookahead)


@pytest.mark.parametrize("export", [False, True])
@pytest.mark.parametrize("f", [lambda x: x + torch.arange(x.size()[1])[:, None],
                               lambda x: x + torch.arange(0, x.shape[1], 1)[:, None]])
def test_other_spellings_of_the_length(f, export):
    x = torch.randn(2, 30, 3)
    gm = export_for_streaming(_Fn(f), x, time_dim=1) if export else None
    assert_streams_equal(_Fn(f), x, time_dim=1, gm=gm, dtype=None)


def test_an_arange_of_an_attention_mask_is_left_to_the_attention_rules():
    def f(x):
        i = torch.arange(x.size(1))
        mask = ((i[None, :] - i[:, None]).abs() < 3) & (x[..., 0] > -100)[:, None]
        return F.scaled_dot_product_attention(x, x, x, attn_mask=mask)

    gm, x = fx.symbolic_trace(_Fn(f)), torch.randn(2, 20, 4)
    assert positions_as_frame_index(gm, x, time_dim=1) is gm


def test_a_model_that_fails_at_the_probe_length_is_left_to_the_analysis():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.randn(25, 3))

        def forward(self, x):
            return x + self.pe[: x.size(1)]

    gm, x = fx.symbolic_trace(M()), torch.randn(2, 20, 3)
    assert positions_as_frame_index(gm, x, time_dim=1, length_step=20) is gm
