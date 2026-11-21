"""Time folded into the batch dim time-major, (T, B, ...) -> (T*B, ...) and back (handlers/shape.py `_fold_spec`).

nn.MultiheadAttention works on (T, B, E) and runs its out-projection on the (T*B, E) fold, so an exported MHA
with a banded attn_mask (its SDPA rewritten to window_attention by sdpa_rewrite.py) streams only through this
fold. The zoo entries `mha_time_major_banded` (the same data path written out for fx) and the `bad_*` fold
entries in model_zoo/unsupported.py run through every layer; these tests pin the exported module itself, the
fold's row order, and its refusals.
"""
from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import UnsupportedOpError, export_for_streaming, streamize
from streamization.axis import classify_graph
from streamization.export import normalize_exported
from streamization.sdpa_rewrite import banded_sdpa_as_window


def _band_disallowed(T, past, future):
    """MHA's bool attn_mask marks the *disallowed* pairs (the opposite of SDPA's)."""
    i = torch.arange(T)
    d = i[None, :] - i[:, None]                                       # j - i
    return ~((d >= -past) & (d <= future))


class BandedMHA(nn.Module):
    def __init__(self, past=3, future=1, embed=8, heads=2, float_mask=False):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed, heads, batch_first=True)
        self.past, self.future, self.float_mask = past, future, float_mask

    def forward(self, x):                                             # (B, T, E)
        mask = _band_disallowed(x.shape[1], self.past, self.future)
        if self.float_mask:
            mask = torch.zeros(mask.shape, dtype=x.dtype).masked_fill(mask, float("-inf"))
        return self.mha(x, x, x, attn_mask=mask, need_weights=False)[0]


# --- the exported nn.MultiheadAttention --------------------------------------------------------------------------------

@pytest.mark.parametrize("batch", [1, 2, 3])
def test_exported_mha_with_a_banded_mask_streams_exactly(batch):
    torch.manual_seed(0)
    m, x = BandedMHA().eval(), torch.randn(batch, 30, 8)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


@pytest.mark.parametrize("past,future,float_mask", [(4, 0, False), (2, 2, True), (0, 0, False)])
def test_exported_mha_mask_variants_stream_exactly(past, future, float_mask):
    torch.manual_seed(0)
    m, x = BandedMHA(past, future, embed=12, heads=3, float_mask=float_mask).eval(), torch.randn(2, 24, 12)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


def test_exported_mha_inside_a_block_streams_exactly():
    """Residual + LayerNorm around the MHA: the fold region sits between ordinary (B, T, E) ops."""
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.att, self.norm, self.ff = BandedMHA(), nn.LayerNorm(8), nn.Linear(8, 8)

        def forward(self, x):
            y = self.norm(x + self.att(x))
            return y + torch.relu(self.ff(y))
    torch.manual_seed(0)
    m, x = Block().eval(), torch.randn(2, 30, 8)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


def test_exported_mha_fold_is_recognised_time_major():
    """The out-projection's reshape folds time-major and the view after it unfolds; nothing in between is a window."""
    torch.manual_seed(0)
    m, x = BandedMHA().eval(), torch.randn(2, 30, 8)
    g = banded_sdpa_as_window(normalize_exported(export_for_streaming(m, x, time_dim=1)), x, 1)
    infos = classify_graph(g, x, 1)
    fold = [i for i in infos.values() if i.spec is not None and (i.spec.extra.get("fold") or (None,))[0] == "fold"]
    unfold = [i for i in infos.values() if i.spec is not None and (i.spec.extra.get("fold") or (None,))[0] == "unfold"]
    assert len(fold) == 1 and len(unfold) == 1
    assert fold[0].spec.extra["fold_major"] == "time"


# --- hand-written time-major folds ------------------------------------------------------------------------------------

class TimeMajorRows(nn.Module):
    """(B, T, C) -> (T, B, C) -> per-row ops on (T*B, C) -> back."""

    def __init__(self, use_flatten=False):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.use_flatten = use_flatten

    def forward(self, x):
        B, T, C = x.shape
        y = x.transpose(0, 1)
        rows = y.flatten(0, 1) if self.use_flatten else y.reshape(T * B, C)
        rows = self.norm(torch.tanh(self.lin(rows)))
        return rows.view(T, B, C).transpose(0, 1) + x


@pytest.mark.parametrize("use_flatten", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_a_hand_written_time_major_fold_streams_exactly(use_flatten, batch):
    assert_streams_equal(TimeMajorRows(use_flatten), torch.randn(batch, 20, 4), time_dim=1)


def test_a_time_major_input_folds_and_unfolds():
    """Input already time-major (T, B, C), time_dim=0, batch_dim=1: (T, B, C) -> (T*B, C) -> (T, B, C)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            T, B, C = x.shape
            return self.lin(x.reshape(T * B, C)).reshape(T, B, C)
    assert_streams_equal(M(), torch.randn(20, 2, 4), time_dim=0, batch_dim=1)


def test_a_framewise_rnn_over_time_major_rows_streams_exactly():
    """An RNN whose *batch* is the time-major rows runs every frame on its own (a dual-path intra-frame RNN)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(4, 4, batch_first=True)

        def forward(self, x):                                         # (B, T, F, C)
            B, T, Fq, C = x.shape
            y, _ = self.rnn(x.transpose(0, 1).reshape(T * B, Fq, C))   # sequence over F, batch = T*B rows
            return y.reshape(T, B, Fq, C).transpose(0, 1)
    assert_streams_equal(M(), torch.randn(2, 16, 3, 4), time_dim=1)


def test_the_batch_major_fold_is_unchanged():
    class M(nn.Module):
        def forward(self, x):
            B, T, C = x.shape
            return torch.tanh(x.reshape(B * T, C)).reshape(B, T, C)
    m, x = M(), torch.randn(2, 20, 4)
    infos = classify_graph(fx.symbolic_trace(m), x, 1)
    assert infos["reshape"].spec.extra["fold_major"] == "batch"
    assert infos["tanh"].spec.extra["fold_major"] == "batch"
    assert_streams_equal(m, x, time_dim=1)


# --- refusals ---------------------------------------------------------------------------------------------------------

def _refused(m, x, time_dim, match):
    for gm in (fx.symbolic_trace(m), export_for_streaming(m, x, time_dim)):
        with pytest.raises(UnsupportedOpError, match=match):
            streamize(gm, x, time_dim)


def test_an_rnn_along_time_major_rows_is_refused():
    from model_zoo import by_name
    e = by_name("bad_rnn_over_time_major_fold")
    _refused(e.build(), e.example_input(), e.time_dim, "RNN runs along a time axis that is folded")


def test_a_window_along_time_major_rows_is_refused():
    from model_zoo import by_name
    e = by_name("bad_conv_over_time_major_fold")
    _refused(e.build(), e.example_input(), e.time_dim, "window op along .* folded into the batch dim")


def test_unfolding_a_time_major_fold_batch_major_is_refused():
    from model_zoo import by_name
    e = by_name("bad_fold_order_swapped")
    _refused(e.build(), e.example_input(), e.time_dim, "time-major fold .* in the other order")


def test_unfolding_a_batch_major_fold_time_major_is_refused():
    class M(nn.Module):
        def forward(self, x):                                         # (B, T, C)
            B, T, C = x.shape
            return torch.tanh(x.reshape(B * T, C)).reshape(T, B, C).transpose(0, 1)
    _refused(M(), torch.randn(2, 20, 4), 1, "batch-major fold .* in the other order")


def test_mixing_fold_orders_is_refused():
    from model_zoo import by_name
    e = by_name("bad_mixed_fold_orders")
    _refused(e.build(), e.example_input(), e.time_dim, "folded into the batch dim in different orders")


def test_returning_time_major_rows_is_refused():
    class M(nn.Module):
        def forward(self, x):
            B, T, C = x.shape
            return torch.tanh(x.transpose(0, 1).reshape(T * B, C))
    _refused(M(), torch.randn(2, 20, 4), 1, "folded into the batch dim; reshape it back")
