"""split / chunk / unbind off the time axis, slices to another tensor's length, and tail crops that hold only what flush
cannot bring.

The three come from one pattern, mamba_ssm's `x, z = xz.chunk(2, dim=1)` and `conv1d(x)[..., :seqlen]` with a conv
padded on both sides. Each is pinned on its own: the pieces of a split against offline, the crop a length slice becomes,
and the frames a crop holds (`analysis._flush_lb`), read off the state specs and the frames a 1-frame feed returns.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import StreamizationError, export_for_streaming, streamize


def _frames_per_feed(res, x, n=6):
    run = res.runner()
    return [run.feed(x[..., i:i + 1].double()).shape[-1] for i in range(n)]


def _held(res) -> list:
    return [s.max_frames for s in res.state_specs if s.role == "hold"]


# ---- split / chunk / unbind ------------------------------------------------------------------------------------------


class Pieces(nn.Module):
    """(B, C, T): every form of the three ops along the channels, the pieces recombined."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv1d(4, 8, 1)

    def forward(self, x):
        a, b = self.proj(x).chunk(2, dim=1)                   # method, chunks
        c, d, e = torch.split(a, [1, 2, 1], dim=1)            # function, sizes
        f = torch.chunk(b, 2, 1)[1]                            # function, positional dim
        g, h = x.split(2, dim=-2)                              # method, size, negative dim
        u = x.unbind(1)                                        # one channel per piece
        return torch.cat([c * torch.sigmoid(f[:, :1]), d + g, e * h[:, :1] + u[3].unsqueeze(1)], 1)


@pytest.mark.parametrize("exported", [False, True])
def test_split_chunk_unbind_along_channels_stream_exactly(exported):
    torch.manual_seed(0)
    m, x = Pieces().eval(), torch.randn(2, 4, 30)
    if exported:
        assert_streams_equal(m, x, gm=export_for_streaming(m, x), dtype=torch.float32)
    else:
        res, _ = assert_streams_equal(m, x)
        assert res.min_hop == 1 and all(s.max_frames == 0 for s in res.state_specs)     # frame-wise throughout


@pytest.mark.parametrize("fn", [
    lambda x: x.chunk(2, -1)[0],
    lambda x: torch.split(x, 10, dim=2)[1],
    lambda x: x.unbind(-1)[0],
])
def test_splitting_the_time_axis_stays_refused(fn):
    class M(nn.Module):
        def forward(self, x):
            return fn(x)
    with pytest.raises(StreamizationError, match="along the time axis"):
        streamize(M(), torch.randn(2, 3, 30))


def test_a_tuple_passed_whole_is_refused_by_name():
    class M(nn.Module):
        def forward(self, x):
            return torch.cat(x.chunk(2, dim=1), 1)
    with pytest.raises(StreamizationError, match="takes the tuple 'chunk' whole"):
        streamize(M(), torch.randn(2, 4, 30))


# ---- slices to another tensor's length ------------------------------------------------------------------------------


class Cut(nn.Module):
    """conv(x)[..., :n] with n = the length of `x`, read in each of the ways a model writes it."""

    def __init__(self, k=4, p=3, read="shape"):
        super().__init__()
        self.conv, self.read = nn.Conv1d(3, 3, k, padding=p), read

    def forward(self, x):
        if self.read == "shape":
            n = x.shape[-1]
        elif self.read == "unpacked":
            _, _, n = x.shape
        else:
            n = x.size(2)
        return self.conv(x)[..., :n]


@pytest.mark.parametrize("read", ["shape", "unpacked", "size"])
@pytest.mark.parametrize("exported", [False, True])
def test_a_slice_to_the_input_length_is_a_constant_crop(read, exported):
    torch.manual_seed(0)
    m, x = Cut(read=read).eval(), torch.randn(2, 3, 30)
    gm = export_for_streaming(m, x) if exported else None
    res, _ = assert_streams_equal(m, x, gm=gm, dtype=torch.float32 if exported else torch.float64)
    crop = [n.spec.crop for n in res.analysis.analysis.infos.values() if n.spec is not None and n.spec.kind.value == "crop_tail"]
    assert crop == [3]


def test_a_slice_to_its_own_length_crops_nothing():
    class M(nn.Module):
        def forward(self, x):
            y = torch.tanh(x)
            return y[..., : y.shape[-1]]
    res, _ = assert_streams_equal(M(), torch.randn(2, 3, 30))
    assert _held(res) == [] and _frames_per_feed(res, torch.randn(2, 3, 6)) == [1] * 6


def test_a_slice_to_a_shorter_tensors_length_holds_its_crop():
    """x[..., :valid_conv(x).shape[-1]] drops the last k - 1 input frames, which nothing brings at flush: they are held."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 4)

        def forward(self, x):
            return x[..., : self.conv(x).shape[-1]] * 2
    res, _ = assert_streams_equal(M().eval(), torch.randn(2, 3, 30))
    assert _held(res) == [3]


def test_a_slice_after_a_stride_streams_when_both_lengths_share_the_rate():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.down, self.conv = nn.Conv1d(3, 3, 2, stride=2), nn.Conv1d(3, 3, 3, padding=2)

        def forward(self, x):
            z = self.down(x)
            return self.conv(z)[..., : z.shape[-1]]
    for T in (30, 31):
        assert_streams_equal(M().eval(), torch.randn(2, 3, T))


@pytest.mark.parametrize("fn, match", [
    (lambda m, x: m.conv(x)[..., : x.shape[-1] // 2], "dynamic"),
    (lambda m, x: m.conv(x)[..., : x.shape[-1] - 1], "dynamic"),
    (lambda m, x: m.conv(x)[..., : F.interpolate(F.avg_pool1d(x, 2), scale_factor=2).shape[-1]], "another frame rate"),
    (lambda m, x: m.conv(x)[..., 1: x.shape[-1]], "dynamic"),
])
def test_other_dynamic_bounds_stay_refused(fn, match):
    """A bound computed from the length, a length that took a stride and an upsample (2 * floor(T / 2): the crop would be
    T % 2), and a dynamic stop with a start."""
    class M(Cut):
        def forward(self, x):
            return fn(self, x)
    with pytest.raises(StreamizationError, match=match):
        streamize(M().eval(), torch.randn(2, 3, 30))


# ---- tail crops hold only what flush cannot bring --------------------------------------------------------------------


@pytest.mark.parametrize("p, crop, held", [(3, 3, []), (3, 2, []), (1, 3, [2]), (0, 2, [2]), (2, 0, [])])
def test_a_crop_holds_only_frames_the_padding_does_not_bring(p, crop, held):
    """conv(padding=p)[..., :-crop]: the last p output frames come from the right padding, at flush; a crop of up to p
    frames drops exactly those, so forward calls emit everything else at once."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 4, padding=p)

        def forward(self, x):
            y = self.conv(x)
            return y[..., :-crop] if crop else y
    x = torch.randn(2, 3, 30)
    res, _ = assert_streams_equal(M().eval(), x)
    assert _held(res) == held


def test_the_frames_flush_brings_add_up_through_a_chain():
    """Two stride-1 convs with right padding 1 and 2, then an activation: flush brings 3 frames, so a crop of 3 holds none."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Conv1d(3, 3, 3, padding=1), nn.Conv1d(3, 3, 5, padding=2)

        def forward(self, x):
            return torch.relu(self.b(self.a(x)))[..., :-3]
    res, _ = assert_streams_equal(M().eval(), torch.randn(2, 3, 30))
    assert _held(res) == []


def test_a_stride_brings_no_frames_it_can_count_on():
    """After a stride the frames flush brings depend on the length, so the crop holds them all, as before."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(3, 3, 3, stride=2, padding=1)

        def forward(self, x):
            return self.conv(x)[..., :-1]
    for T in (30, 31):
        res, _ = assert_streams_equal(M().eval(), torch.randn(2, 3, T))
        assert _held(res) == [1]


def test_mamba_ssms_short_conv_has_no_delay():
    """The original form: padded on both sides and cut back with `[..., :seqlen]`; one frame out per frame in."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, 4, 4, padding=3, groups=4)

        def forward(self, x):
            seqlen = x.shape[-1]
            return F.silu(self.conv(x)[..., :seqlen])
    x = torch.randn(2, 4, 30)
    res, _ = assert_streams_equal(M().eval(), x)
    assert _frames_per_feed(res, x) == [1] * 6 and _held(res) == []
