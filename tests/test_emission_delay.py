"""Emission delays the receptive field does not show, against the horizon of the frame-count simulation.

A crop, a transposed conv's padding / hold and a window with k < s all make the stream wait without widening
[a, b]: a shift cancels in b - a, held frames are in neither. Each case here waits longer than the 64-frame
floor of the horizon, so its counts, states and sync decision are wrong unless the horizon follows the delay.
The expected delays and state sizes are worked out by hand, not read back from the analysis.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from helpers import prepare_stream, tolerances
from streamization import streamize
from streamization.report import measure_working_buffer
from streamization.runner import SteadyRunner, verify_equivalence


class TailCrop(nn.Module):
    def forward(self, x):
        return x[..., :-100]


class TailCrops(nn.Module):
    """Three holds of 30 frames: none reaches the floor alone, their sum does."""

    def forward(self, x):
        return x[..., :-30][..., :-30][..., :-30]


class TailSync(nn.Module):
    """Neither branch emits within 64 frames; their one frame of difference used to broadcast against an empty chunk."""

    def forward(self, x):
        return x[..., :-100] + F.pad(x[..., :-101], (0, 1))


class TailSyncWide(nn.Module):
    def forward(self, x):
        return x[..., :-100] + F.pad(x[..., :-150], (0, 50))


class SyncThenTailCrop(nn.Module):
    """The later branch is the second operand, and a hold follows the sync: the delays add up from the later one."""

    def forward(self, x):
        return (x[..., :-100] + F.pad(x[..., :-150], (0, 50)))[..., :-30]


class HeadSync(nn.Module):
    def forward(self, x):
        return x[..., 100:] + F.pad(x[..., 101:], (0, 1))


class ConvThenHeadCrop(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 1, 3, padding=1)

    def forward(self, x):
        return self.c(x)[..., 100:]


class ConvT(nn.Module):
    def __init__(self, k, s, p, op=0):
        super().__init__()
        self.c = nn.ConvTranspose1d(1, 1, k, s, p, output_padding=op)

    def forward(self, x):
        return self.c(x)


class ConvTSync(ConvT):
    def forward(self, x):
        y = self.c(x)
        return y + F.pad(y[..., :-1], (0, 1))


class ShortKernels(nn.Module):
    """k < s three times: the last frame reads nothing ahead and still waits 124 frames."""

    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = (nn.Conv1d(1, 1, 1, 5) for _ in range(3))

    def forward(self, x):
        return self.c(self.b(self.a(x)))


class StrideThenTailCrop(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 1, 1, 3)

    def forward(self, x):
        return self.c(x)[..., :-40]


# (model, input frames until every count is periodic, {role: the steady frames of its states, in graph order})
CASES = {
    "tail": (TailCrop, 100, {"hold": [100]}),
    "tail_chain": (TailCrops, 90, {"hold": [30, 30, 30]}),
    "tail_sync": (TailSync, 101, {"hold": [100, 101], "fifo": [0], "sync": [1]}),
    "tail_sync_wide": (TailSyncWide, 150, {"hold": [100, 150], "fifo": [0], "sync": [50]}),
    "sync_then_tail": (SyncThenTailCrop, 180, {"hold": [100, 150, 30], "fifo": [0], "sync": [50]}),
    "head_sync": (HeadSync, 101, {"drop": [0, 0], "fifo": [0], "sync": [1]}),
    "conv_head": (ConvThenHeadCrop, 101, {"fifo": [2], "drop": [0]}),
    "convt_stride": (lambda: ConvT(3, 3, 100), 67, {"tail": [0], "drop": [0], "hold": [100]}),
    "convt_output_padding": (lambda: ConvT(1, 3, 100, 2), 67, {"tail": [0], "drop": [0], "hold": [100]}),
    "convt": (lambda: ConvT(3, 1, 100), 198, {"tail": [2], "drop": [0], "hold": [98]}),
    "convt_sync": (lambda: ConvTSync(3, 1, 100), 199,
                   {"tail": [2], "drop": [0], "hold": [98, 1], "fifo": [0], "sync": [1]}),
    "short_kernels": (ShortKernels, 124, {"fifo": [0, 0, 0]}),
    "stride_tail": (StrideThenTailCrop, 122, {"fifo": [0], "hold": [40]}),
}
FRAMES = 512


def _model(name):
    torch.manual_seed(0)
    return CASES[name][0]().eval(), torch.randn(1, 1, FRAMES)


def _frames(res, states):
    return [t.shape[s.time_dim] for s, t in zip(res.state_specs, states)]


@pytest.mark.parametrize("name", list(CASES))
def test_delayed_output_streams_exactly(name):
    model, x = _model(name)
    res, _ = assert_streams_equal(model, x)            # hop 1, H, 2H, H + 1, L // 3, L and random chunkings
    assert FRAMES % 7
    gm, res, x = prepare_stream(model, x)
    rtol, atol = tolerances(x)
    verify_equivalence(gm, res, x, hops=[7], rtol=rtol, atol=atol)


@pytest.mark.parametrize("hop", [1, 7, FRAMES])
@pytest.mark.parametrize("name", ["tail_sync", "tail_sync_wide", "head_sync", "convt_sync"])
def test_delayed_branches_are_synchronised_in_float32(name, hop):
    """The call a user makes: float32, the bare module, `runner().run`. The wrong output was shorter, not an error."""
    model, x = _model(name)
    res = streamize(model, x)
    with torch.no_grad():
        want, got = model(x), res.runner().run(x, hop=hop)
    assert got.shape == want.shape
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", list(CASES))
def test_flush_just_past_the_delay(name):
    """The input ends a few frames after the first output: with and without those frames given to the flush."""
    _, warm, _ = CASES[name]
    model, x = _model(name)
    gm, res, x = prepare_stream(model, x)
    x = x[..., :warm + 3]
    with torch.no_grad():
        want = gm(x)
        assert want.shape[-1] > 0
        for cut in (warm + 3, warm, 0):
            runner = res.runner()
            got = torch.cat([runner.feed(x[..., :cut]), runner.flush(x[..., cut:])], -1)
            assert got.shape == want.shape and torch.allclose(got, want, rtol=1e-9, atol=1e-10), cut


@pytest.mark.parametrize("name", list(CASES))
def test_horizon_covers_the_delay(name):
    _, warm, _ = CASES[name]
    model, x = _model(name)
    an = streamize(model, x).analysis.analysis
    assert an.T_warm == warm
    assert an.T_max >= warm + an.min_hop


@pytest.mark.parametrize("name", list(CASES))
def test_state_sizes_are_those_of_a_warmed_runner(name):
    _, _, steady = CASES[name]
    model, x = _model(name)
    res = streamize(model, x)
    claimed = {}
    for s in res.state_specs:
        claimed.setdefault(s.role, []).append(s.steady_frames)
    assert claimed == steady

    runner = res.runner()
    with torch.no_grad():
        runner.feed(x[..., :0])                          # T = 0 is in the analysed maximum
        peak = _frames(res, runner.states)
        for i in range(FRAMES // res.min_hop * res.min_hop):
            runner.feed(x[..., i:i + 1])
            peak = list(map(max, peak, _frames(res, runner.states)))
    assert _frames(res, runner.states) == [s.steady_frames for s in res.state_specs]
    assert peak == [s.max_frames for s in res.state_specs]
    assert sum(t.numel() * t.element_size() for t in runner.states) == res.analysis.keeping_bytes


def test_tail_crop_reports_its_hundred_frames():
    res = streamize(TailCrop(), torch.randn(1, 1, FRAMES))
    assert (res.analysis.keeping_bytes, res.analysis.keeping_bytes_max) == (400, 400)


@pytest.mark.parametrize("name, delays", [("tail_sync", [1, 0]), ("tail_sync_wide", [50, 0])])
def test_sync_details_see_a_delay_past_the_floor(name, delays):
    model, x = _model(name)
    (detail,) = streamize(model, x).analysis.analysis.sync_details()
    assert [b["delay_steady"] for b in detail["branches"]] == delays
    assert [b["delay_max"] for b in detail["branches"]] == delays


@pytest.mark.parametrize("hops", [1, 3])
@pytest.mark.parametrize("name", list(CASES))
def test_export_steady_after_the_delay(name, hops):
    _, warm, _ = CASES[name]
    model, x = _model(name)
    res = streamize(model, x)
    hop = hops * res.min_hop
    steady = res.export_steady(hop)
    assert steady.warmup_calls <= -(-warm // hop)
    with torch.no_grad():
        # steady calls: the same ops on the same values, bit for bit
        ref, run = res.runner(), SteadyRunner(res, steady)
        for k in range(x.shape[-1] // hop):
            c = x[..., k * hop:(k + 1) * hop]
            assert torch.equal(run.feed(c), ref.feed(c)), k
        # the whole run, flush included: a steady state is a strided view where the eager graph had a copy,
        # so the flush's kernel may round differently in the last bit (seen on Linux CPU, not on macOS)
        rtol, atol = tolerances(x)
        torch.testing.assert_close(SteadyRunner(res, steady).run(x), res.runner().run(x, hop=hop), rtol=rtol, atol=atol)


def test_export_steady_of_a_delay_is_static():
    model, x = _model("tail_sync")
    res = streamize(model, x)
    steady = res.export_steady(50, static_warmup=True)
    assert len(steady.warmup) == steady.warmup_calls == 3
    steady.export()
    with torch.no_grad():
        got = SteadyRunner(res, steady, warmup_programs=[w.gm for w in steady.warmup]).run(x)
        assert torch.equal(got, res.runner().run(x, hop=50))


# ---------------------------------------------------------------------------------------
# the period: a hop that does not divide H sees every phase, up to T_warm + H
# ---------------------------------------------------------------------------------------


class LeftPadThenStride(nn.Module):
    """No delay at all, and the fullest FIFO is at T = 69: only the period puts it inside the horizon."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 1, 1, 100)

    def forward(self, x):
        return self.c(F.pad(x, (130, 0)))


class ShiftedGrids(nn.Module):
    """The branches first differ at T = 90."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv1d(1, 1, 1, 100), nn.Conv1d(1, 1, 30, 100)

    def forward(self, x):
        return self.a(x) + self.b(F.pad(x, (10, 19)))


@pytest.mark.filterwarnings("ignore:hop=")
def test_max_state_covers_a_whole_period():
    res = streamize(LeftPadThenStride(), torch.randn(1, 1, FRAMES), hop=1)
    assert [s.max_frames for s in res.state_specs] == [0, 99]


@pytest.mark.filterwarnings("ignore:hop=")
def test_sync_decision_covers_a_whole_period():
    torch.manual_seed(0)
    model, x = ShiftedGrids(), torch.randn(1, 1, FRAMES)
    res = streamize(model, x, hop=1)
    assert [s.max_frames for s in res.state_specs if s.role == "sync"] == [1]
    verify_equivalence(model, res, x, hops=[1, 7, FRAMES], rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------------------
# the working buffer is measured on a warm stream
# ---------------------------------------------------------------------------------------


class ShortTailCrop(nn.Module):
    """Warm within the call limit, but with no lookahead to say so."""

    def forward(self, x):
        return x[..., :-30]


class LongLookahead(nn.Module):
    """Delay = lookahead = 100, past the 64 calls the measurement may feed."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 1, 201, padding=100)

    def forward(self, x):
        return self.c(x) + x


@pytest.mark.parametrize("build", [ShortTailCrop, LongLookahead, TailSyncWide, lambda: ConvT(3, 1, 100)])
def test_working_buffer_is_that_of_a_warmed_stream(build):
    torch.manual_seed(0)
    res = streamize(build(), torch.randn(1, 1, FRAMES))
    assert res.analysis.working_bytes == measure_working_buffer(res, n_warmup=300)[0]


class DelayedCount(nn.Module):
    """A frame count waits 150 frames for a conv and is then divided by, and the position table ends at 128:
    warming this stream by feeding it would run off the table, and zero-filled states would divide by zero."""

    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(1, 1, 301, padding=150)
        self.pe = nn.Parameter(torch.randn(128))

    def forward(self, x):
        count = torch.ones_like(x[:, 0], dtype=torch.long).cumsum(-1)
        return self.c(x)[:, 0].long() // count + self.pe[:x.size(-1)]


@pytest.mark.filterwarnings("ignore:the model only runs for some sequence lengths")
def test_working_buffer_measurement_needs_no_warm_up_past_the_call_limit():
    res = streamize(DelayedCount(), torch.randn(1, 1, 100))
    assert res.analysis.analysis.T_warm == 150
    assert res.analysis.working_bytes > 0
