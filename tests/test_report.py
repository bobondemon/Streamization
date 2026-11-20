import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import Seq, by_name
from streamization.report import measure_working_buffer


def _state_bytes(states):
    return sum(s.numel() * s.element_size() for s in states)


def test_keeping_buffer_matches_measured_state_sizes():
    torch.manual_seed(0)
    e = by_name("crnn")
    m, x = e.build(), e.example_input()
    res, _ = assert_streams_equal(m, x, time_dim=e.time_dim)
    r = res.runner()
    hop = res.hop
    for i in range(0, x.shape[-1] - hop + 1, hop):
        r.feed(x[..., i:i + hop])
    assert _state_bytes(r.states) == res.analysis.keeping_bytes
    assert res.analysis.keeping_bytes_max >= res.analysis.keeping_bytes


def test_working_buffer_peak_bounds():
    torch.manual_seed(0)
    m = Seq(nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 2, 3, padding=1))
    x = torch.randn(1, 2, 40)
    res, _ = assert_streams_equal(m, x)
    rep = res.analysis
    assert rep.working_bytes is not None and rep.working_peak_node is not None
    peak, node, per_orig = measure_working_buffer(res)
    assert peak == rep.working_bytes
    # at least the input chunk + all states + the widest intermediate (16 channels x hop frames)
    chunk = res.hop * 2 * 4
    assert peak >= chunk + rep.keeping_bytes + 16 * res.hop * 4
    assert set(per_orig) <= set(n for n in rep.analysis.order)


def test_report_table_and_dict():
    torch.manual_seed(0)
    e = by_name("unet_convt")
    res, _ = assert_streams_equal(e.build(), e.example_input(), time_dim=e.time_dim)
    table = res.analysis.to_table()
    assert "e2" in table and "keeping buffer" in table and "working buffer" in table
    d = res.analysis.to_dict()
    json.dumps(d)           # serialisable
    assert d["min_hop"] == res.min_hop and len(d["states"]) == len(res.state_specs)

def test_branch_alignment_section():
    class Misaligned(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3)
            self.b = nn.Conv1d(2, 2, 3)

        def forward(self, x):
            return torch.relu(self.a(F.pad(x, (0, 2)))) + torch.relu(self.b(F.pad(x, (1, 1)))) + x

    torch.manual_seed(0)
    res, _ = assert_streams_equal(Misaligned(), torch.randn(1, 2, 40))
    sync = res.analysis.analysis.sync_details()
    assert [d["node"] for d in sync] == ["add", "add_1"]
    first = {b["input"]: b for b in sync[0]["branches"]}
    assert first["relu"]["centre"] == 1 and first["relu"]["delay_steady"] == 0
    assert first["relu_1"]["centre"] == 0 and first["relu_1"]["delay_steady"] == 1
    assert sync[0]["misaligned"] and sync[0]["centre_spread"] == 1
    second = {b["input"]: b for b in sync[1]["branches"]}
    assert second["x"]["delay_steady"] == 2
    table = res.analysis.to_table()
    assert "MISALIGNED" in table and "delay=2" in table
    d = res.analysis.to_dict()
    json.dumps(d)
    assert d["sync"][0]["misaligned"] is True

    class Aligned(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3, padding=1)
            self.b = nn.Conv1d(2, 2, 5, padding=2)

        def forward(self, x):
            return self.a(x) + self.b(x)

    res, _ = assert_streams_equal(Aligned(), torch.randn(1, 2, 40))
    sync = res.analysis.analysis.sync_details()
    assert len(sync) == 1 and not sync[0]["misaligned"]
    b = {x["input"]: x for x in sync[0]["branches"]}
    assert b["a"]["delay_steady"] == 1 and b["b"]["delay_steady"] == 0   # same centre, different lookahead
    assert "-> aligned" in res.analysis.to_table()


def _sync_details(model, x):
    res, _ = assert_streams_equal(model, x)
    return {d["node"]: d for d in res.analysis.analysis.sync_details()}


def test_sync_details_spread_is_the_gap_between_centres():
    """Centres 1 and 2, neither of them 0: the spread is their difference, not their sum."""
    class Shifted(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(2, 2, 3)
            self.b = nn.Conv1d(2, 2, 5)

        def forward(self, x):                                 # reach [0, 2] (centre 1) and [0, 4] (centre 2)
            return torch.relu(self.a(F.pad(x, (0, 2)))) + torch.relu(self.b(F.pad(x, (0, 4))))

    torch.manual_seed(0)
    (d,) = _sync_details(Shifted(), torch.randn(1, 2, 40)).values()
    assert sorted(b["centre"] for b in d["branches"]) == [1, 2]
    assert d["misaligned"] and d["centre_spread"] == 1


def test_sync_details_an_unbounded_branch_has_no_centre():
    """A recurrent branch reaches back to the start of the stream: no centre, and it cannot make the node misaligned."""
    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(2, 2, batch_first=True)
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):                                 # (B, C, T)
            y, _ = self.g(x.transpose(1, 2))
            return y.transpose(1, 2) + self.c(x)

    torch.manual_seed(0)
    (d,) = _sync_details(Mixed(), torch.randn(1, 2, 40)).values()
    centres = {b["input"]: b["centre"] for b in d["branches"]}
    assert sorted(centres.values(), key=lambda c: c is not None) == [None, 0]
    assert not d["misaligned"] and d["centre_spread"] == 0


def test_sync_details_all_branches_unbounded_have_zero_spread():
    class TwoRnns(nn.Module):
        def __init__(self):
            super().__init__()
            self.g1 = nn.GRU(2, 2, batch_first=True)
            self.g2 = nn.GRU(2, 2, batch_first=True)

        def forward(self, x):
            u = x.transpose(1, 2)
            return (self.g1(u)[0] + self.g2(u)[0]).transpose(1, 2)

    torch.manual_seed(0)
    (d,) = _sync_details(TwoRnns(), torch.randn(1, 2, 40)).values()
    assert all(b["centre"] is None for b in d["branches"])
    assert not d["misaligned"] and d["centre_spread"] == 0
