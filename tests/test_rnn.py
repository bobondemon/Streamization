import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from model_zoo.rnn import RNNHead


@pytest.mark.parametrize("cls", [nn.RNN, nn.GRU, nn.LSTM])
@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("layers", [1, 2])
def test_rnn_family(cls, batch_first, layers):
    torch.manual_seed(0)
    m = RNNHead(cls(3, 4, num_layers=layers, batch_first=batch_first), nn.Linear(4, 2))
    x = torch.randn(2, 25, 3) if batch_first else torch.randn(25, 2, 3)
    res, err = assert_streams_equal(m, x, time_dim=1 if batch_first else 0, batch_dim=0 if batch_first else 1, hops=[1, 4, 25])
    roles = sorted(s.role for s in res.state_specs)
    assert roles == (["c", "h"] if cls is nn.LSTM else ["h"])
    assert res.state_specs[0].shape[1] == "B"


def test_final_hidden_state_matches_offline():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(3, 4, batch_first=True)

        def forward(self, x):
            y, h = self.g(x)
            return y, h
    torch.manual_seed(0)
    assert_streams_equal(M(), torch.randn(2, 20, 3), time_dim=1, hops=[1, 3, 20])


def test_empty_chunks_during_warmup():
    """hop=1 into a k=5 valid conv feeds the GRU zero frames for the first 4 calls."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 3, 5)
            self.g = nn.GRU(3, 2, batch_first=True)

        def forward(self, x):
            y, _ = self.g(self.c(x).transpose(1, 2))
            return y
    torch.manual_seed(0)
    m = M().eval()
    x = torch.randn(1, 2, 20)
    res, _ = assert_streams_equal(m, x, hops=[1, 2, 20])
    r = res.runner()
    for i in range(4):
        y = r.feed(x[..., i:i + 1])
        assert y.shape[1] == 0
    assert torch.equal(r.states[-1], torch.zeros_like(r.states[-1]))   # hidden untouched by empty chunks
    y = r.feed(x[..., 4:5])
    assert y.shape[1] == 1


def test_init_state_with_other_batch_size():
    torch.manual_seed(0)
    m = RNNHead(nn.GRU(3, 4, batch_first=True), nn.Linear(4, 2)).eval().double()   # res below is float64
    x = torch.randn(2, 20, 3, dtype=torch.float64)
    res, _ = assert_streams_equal(m, x, time_dim=1)
    r = res.runner(batch_size=5)
    x5 = torch.randn(5, 20, 3, dtype=torch.float64)
    out = r.run(x5)
    assert torch.allclose(out, m(x5), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("cls", [nn.GRU, nn.LSTM])
def test_reported_buffers_are_not_truncated_downstream_of_an_rnn(cls):
    """An RNN sets a = -inf, which used to collapse the simulation horizon and understate the buffers.

    The two branches differ by 99 frames of lookahead, so the delay line needs 99 frames -- more than
    the 64-frame floor the horizon fell back to. The report must match what the runner actually holds.
    """
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = cls(4, 4, batch_first=True)
            self.big = nn.Conv1d(4, 4, 201, padding=100)     # lookahead 100
            self.small = nn.Conv1d(4, 4, 3, padding=1)       # lookahead 1

        def forward(self, x):                                 # (B, 4, T)
            h, _ = self.rnn(x.transpose(1, 2))
            h = h.transpose(1, 2)
            return self.big(h) + self.small(h)

    torch.manual_seed(0)
    x = torch.randn(1, 4, 600, dtype=torch.float64)          # res below is float64
    res, _ = assert_streams_equal(M(), x, hops=[1, 7, 600])
    assert res.analysis.to_dict()["receptive_field"] == float("inf")

    runner = res.runner()
    peak = {}
    for i in range(0, x.shape[-1], res.hop):
        runner.feed(x[..., i:i + res.hop])
        for spec, t in zip(res.state_specs, runner.states):
            if spec.time_dim is not None:
                peak[spec.name] = max(peak.get(spec.name, 0), t.shape[spec.time_dim])

    for spec in res.state_specs:
        if spec.time_dim is not None:
            assert spec.max_frames == peak[spec.name], \
                f"{spec.name}: report says {spec.max_frames} frames, runner holds {peak[spec.name]}"

    sync = [s for s in res.state_specs if s.role == "sync"]
    assert [s.max_frames for s in sync] == [99]               # not the 63 of a 64-frame horizon


class _AlongFrequency(nn.Module):
    """(B, T, F, C): time folded into the batch, one GRU run along F for every frame."""

    def __init__(self, batch_first):
        super().__init__()
        self.batch_first = batch_first
        self.g = nn.GRU(3, 4, batch_first=batch_first)

    def forward(self, x):
        b, t, f, c = x.shape
        y = x.reshape(b * t, f, c)
        y = self.g(y if self.batch_first else y.transpose(0, 1))[0]
        return (y if self.batch_first else y.transpose(0, 1)).reshape(b, t, f, 4)


@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "seq_first"])
@pytest.mark.parametrize("path", ["fx", "export"])
def test_gru_along_frequency_with_time_folded_into_the_batch(batch_first, path):
    """Frame-wise RNN: the folded batch is B*T rows, and the zero h0 must be re-sized to the rows of the live chunk.

    The ATen form (path 'export') reads the row count from the batch axis, which is dim 0 for batch_first and dim 1
    otherwise; getting that wrong passes for one layout and breaks the other.
    """
    from streamization import export_for_streaming
    torch.manual_seed(0)
    m, x = _AlongFrequency(batch_first).eval(), torch.randn(2, 20, 5, 3)
    if path == "fx":
        _, err = assert_streams_equal(m, x, time_dim=1)
    else:
        gm = export_for_streaming(m, x, 1, 0)
        _, err = assert_streams_equal(gm, x, time_dim=1, gm=gm, dtype=None)
    assert err < 1e-5


def test_constant_h0_held_by_a_nested_submodule():
    """h0 is a get_attr node whose target is dotted ('sub.h0'): resolved through the submodule, not on the root."""

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = nn.Module()
            self.sub.register_buffer("h0", torch.randn(1, 2, 4))
            self.g = nn.GRU(3, 4, batch_first=True)

        def forward(self, x):
            return self.g(x, self.sub.h0)[0]

    torch.manual_seed(0)
    _, err = assert_streams_equal(M().eval(), torch.randn(2, 30, 3), time_dim=1)
    assert err < 1e-5


# --- the flat ATen / streamization:: RNN ops, per flavour and per call shape -------------------------------------
class _Along(nn.Module):
    """Folded-time RNN of any flavour; returns the last hidden state too, so the h (and c) outputs are consumed."""

    def __init__(self, cell, batch_first, layers=1, use_h=False):
        super().__init__()
        self.batch_first, self.use_h, self.lstm = batch_first, use_h, cell is nn.LSTM
        self.r = cell(3, 4, num_layers=layers, batch_first=batch_first)

    def forward(self, x):
        b, t, f, c = x.shape
        y = x.reshape(b * t, f, c)
        out, h = self.r(y if self.batch_first else y.transpose(0, 1))
        out = (out if self.batch_first else out.transpose(0, 1)).reshape(b, t, f, 4)
        if self.use_h:
            hh = h[0] if self.lstm else h                                  # LSTM: (h, c); a Proxy is no tuple
            out = out + hh[-1].reshape(b, t, 1, 4)
            if self.lstm:
                out = out * (1 + 0.1 * h[1][-1].reshape(b, t, 1, 4))
        return out


def _rnn_cells():
    return {"lstm": nn.LSTM, "gru": nn.GRU, "rnn_tanh": nn.RNN,
            "rnn_relu": lambda *a, **k: nn.RNN(*a, nonlinearity="relu", **k)}


@pytest.mark.parametrize("cell", list(_rnn_cells()))
@pytest.mark.parametrize("batch_first", [True, False], ids=["batch_first", "seq_first"])
@pytest.mark.parametrize("use_h", [False, True], ids=["out", "out+h"])
@pytest.mark.parametrize("path", ["fx", "export"])
def test_every_rnn_flavour_folded_into_the_batch_streams_exactly(cell, batch_first, use_h, path):
    from streamization import export_for_streaming
    torch.manual_seed(1)
    m, x = _Along(_rnn_cells()[cell], batch_first, layers=2, use_h=use_h).eval(), torch.randn(2, 18, 5, 3)
    if path == "fx" and cell == "lstm" and use_h:
        # Known limitation: the (h, c) pair of an nn.LSTM module is a nested tuple, and the `folded` mark does not
        # survive getitem(getitem(r, 1), 0). It is rejected by name, never streamed wrong; the ATen form is fine.
        from streamization import StreamizationError, streamize
        with pytest.raises(StreamizationError) as e:
            streamize(torch.fx.symbolic_trace(m), x, 1, batch_dim=0)
        assert e.value.node
        return
    if path == "fx":
        _, err = assert_streams_equal(m, x, time_dim=1)
    else:
        gm = export_for_streaming(m, x, 1, 0)
        _, err = assert_streams_equal(gm, x, time_dim=1, gm=gm, dtype=None)
    assert err < 1e-5


class _Seq(nn.Module):
    def __init__(self, cell, h0=None, bidirectional=False, dropout=0.0, layers=1):
        super().__init__()
        self.r = cell(3, 4, num_layers=layers, batch_first=True, bidirectional=bidirectional, dropout=dropout)
        self.init = h0
        if h0 is not None:
            for i, h in enumerate(h0):
                self.register_buffer(f"h{i}", h)

    def forward(self, x):
        if self.init is None:
            return self.r(x)[0]
        hs = tuple(getattr(self, f"h{i}") for i in range(len(self.init)))
        return self.r(x, hs if len(hs) > 1 else hs[0])[0]


@pytest.mark.parametrize("cell", ["lstm", "gru", "rnn_tanh"])
@pytest.mark.parametrize("path", ["fx", "export"])
def test_constant_initial_state_of_every_flavour_streams_exactly(cell, path):
    from streamization import export_for_streaming
    torch.manual_seed(2)
    n = 2 if cell == "lstm" else 1
    m = _Seq(_rnn_cells()[cell], h0=[torch.randn(1, 2, 4) for _ in range(n)]).eval()
    x = torch.randn(2, 20, 3)
    if path == "fx":
        assert_streams_equal(m, x, time_dim=1)
    else:
        gm = export_for_streaming(m, x, 1, 0)
        assert_streams_equal(gm, x, time_dim=1, gm=gm, dtype=None)


@pytest.mark.parametrize("cell", ["lstm", "gru"])
def test_bidirectional_rnn_is_rejected_by_name_after_export(cell):
    from streamization import StreamizationError, export_for_streaming, streamize
    m = _Seq(_rnn_cells()[cell], bidirectional=True).eval()
    x = torch.randn(2, 20, 3)
    gm = export_for_streaming(m, x, 1, 0)
    with pytest.raises(StreamizationError, match="bidirectional") as e:
        streamize(gm, x, 1, batch_dim=0)
    assert e.value.node


def test_rnn_with_a_computed_initial_state_is_rejected_by_name_after_export():
    from streamization import StreamizationError, export_for_streaming, streamize

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(3, 4, batch_first=True)
            self.p = nn.Parameter(torch.randn(1, 2, 4))

        def forward(self, x):
            return self.g(x, self.p * 2)[0]

    x = torch.randn(2, 20, 3)
    gm = export_for_streaming(M().eval(), x, 1, 0)
    with pytest.raises(StreamizationError, match="initial state") as e:
        streamize(gm, x, 1, batch_dim=0)
    assert e.value.node
