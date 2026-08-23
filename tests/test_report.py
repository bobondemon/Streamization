import json

import torch
import torch.nn as nn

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
