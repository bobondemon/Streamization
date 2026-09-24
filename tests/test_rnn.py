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
