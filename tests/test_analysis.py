import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import AlignmentError
from streamization.analysis import analyze
from helpers import classify


def analyze_model(m, x, time_dim=-1, hop=None):
    gm, infos = classify(m, x, time_dim)
    return gm, infos, analyze(gm, infos, hop=hop)


class Seq(nn.Module):
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)

    def forward(self, x):
        return self.body(x)


# ---------------------------------------------------------------------------------------
# closed form vs simulated counts
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("convs", [
    [(3, 1, 1, 1)],
    [(5, 2, 2, 1), (3, 1, 1, 1)],
    [(4, 1, 1, 2), (3, 2, 0, 1), (2, 2, 0, 1)],
    [(7, 3, 3, 1), (3, 1, 2, 3)],
])
def test_window_chain_counts_match_closed_form(convs):
    mods = [nn.Conv1d(2, 2, k, stride=s, padding=p, dilation=d) for k, s, p, d in convs]
    gm, infos, an = analyze_model(Seq(*mods), torch.randn(1, 2, 100))
    out = an.output_infos[0]
    S, b = out.S, out.b
    T = np.arange(an.T_max + 1)
    expected = np.array([max(0, math.floor((t - 1 - b) / S) + 1) for t in T])
    assert np.array_equal(out.counts, expected)


def test_residual_sync_surplus():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            return self.c(x) + x

    gm, infos, an = analyze_model(M(), torch.randn(1, 2, 40), hop=4)
    add = infos["add"]
    assert add.needs_sync and set(add.sync_surplus) == {"c", "x"} and add.sync_surplus["c"].max() == 0
    assert add.sync_surplus["x"][4] == 1 and add.sync_surplus["x"][8] == 1
    st = [s for s in an.state_specs if s.role == "sync"]
    assert len(st) == 1 and st[0].steady_frames == 1 and st[0].init_frames == 0
    fifo = [s for s in an.state_specs if s.role == "fifo"][0]
    assert fifo.init_frames == 1 and fifo.steady_frames == 2


def test_min_hop_fractional_rates():
    m = Seq(nn.Conv1d(2, 2, 4, stride=2), nn.ConvTranspose1d(2, 2, 3, stride=3), nn.Conv1d(2, 2, 2, stride=2))
    gm, infos, an = analyze_model(m, torch.randn(1, 2, 60))
    assert an.min_hop == 4
    S = [infos[n].S for n in ("x", "body_0", "body_1", "body_2")]
    assert S == [Fraction(1), Fraction(2), Fraction(2, 3), Fraction(4, 3)]
    assert [infos[n].out_frames_per_call for n in ("x", "body_0", "body_1", "body_2")] == [4, 2, 6, 3]


def test_alignment_error_on_rate_mismatch():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 2, stride=2)

        def forward(self, x):
            return self.c(x) + x[..., : x.size(-1) // 2]  # same length, different rate

    with pytest.raises(Exception):  # either UnsupportedOpError (prefix slice) or AlignmentError
        analyze_model(M(), torch.randn(1, 2, 40))

    class M2(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 2, stride=2)
            self.p = nn.AvgPool1d(2, stride=2)

        def forward(self, x):
            return self.c(x) + self.p(x)  # both rate 1/2 -> OK

    gm, infos, an = analyze_model(M2(), torch.randn(1, 2, 40))
    assert infos["add"].S == 2

    # branches with different S necessarily have different lengths -> caught by shape tracking
    class M4(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 1, stride=2)
            self.u = nn.Upsample(scale_factor=2)

        def forward(self, x):
            return torch.cat([self.c(x), self.u(x)], dim=1)

    with pytest.raises(Exception):
        analyze_model(M4(), torch.randn(1, 2, 40))


# ---------------------------------------------------------------------------------------
# empirical receptive field == [a, b]
# ---------------------------------------------------------------------------------------

def empirical_dependencies(m, x, time_dim, out_time_dim):
    """For each output frame j, the set of input frames it depends on (via autograd)."""
    x = x.clone().requires_grad_(True)
    y = m(x)
    L_out = y.shape[out_time_dim]
    deps = {}
    for j in range(L_out):
        g, = torch.autograd.grad(y.narrow(out_time_dim, j, 1).sum(), x, retain_graph=True)
        mask = g.abs().movedim(time_dim, 0).flatten(1).sum(1) > 0
        deps[j] = set(torch.nonzero(mask).flatten().tolist())
    return deps


LINEAR_MODELS = {
    "conv_stack": lambda: Seq(nn.Conv1d(2, 3, 5, stride=2, padding=2), nn.Conv1d(3, 2, 3, padding=1)),
    "dilated": lambda: Seq(nn.Conv1d(2, 2, 3, dilation=2, padding=2), nn.Conv1d(2, 2, 3, dilation=4, padding=4)),
    "asym_pad": lambda: Seq(nn.ConstantPad1d((4, 0), 0.0), nn.Conv1d(2, 2, 5), nn.AvgPool1d(3, stride=2, padding=1)),
    "convT": lambda: Seq(nn.Conv1d(2, 2, 4, stride=2, padding=1), nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1)),
    "convT_big_pad": lambda: Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=3, output_padding=1)),
    "upsample": lambda: Seq(nn.Conv1d(2, 2, 3, stride=3), nn.Upsample(scale_factor=3), nn.Conv1d(2, 2, 2)),
    "crop": lambda: _Crop(),
    "residual": lambda: _Res(),
}


class _Crop(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(2, 2, 3, padding=2)

    def forward(self, x):
        return self.c(x)[..., 2:][..., :-1]


class _Res(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(2, 2, 5, padding=1)
        self.d = nn.Conv1d(2, 2, 3, padding=0)

    def forward(self, x):
        return self.c(x) + self.d(x)


@pytest.mark.parametrize("name", list(LINEAR_MODELS))
def test_empirical_rf_matches_analysis(name):
    torch.manual_seed(0)
    m = LINEAR_MODELS[name]().eval()
    x = torch.randn(1, 2, 48)
    gm, infos, an = analyze_model(m, x)
    out = an.output_infos[0]
    S, a, b = out.S, out.a, out.b
    deps = empirical_dependencies(m, x, 2, out.spec.out_time_dim)
    L = x.shape[-1]
    # bounds are tight along integer-stride paths; fractional rates (convT / upsample) give a superset
    tight = name in ("conv_stack", "asym_pad", "crop", "residual")
    for j, d in deps.items():
        lo = math.ceil(j * S + a)
        hi = math.floor(j * S + b)
        expected = set(range(max(lo, 0), min(hi, L - 1) + 1))
        assert d <= expected, (name, j, d, expected)
        if tight and expected:
            assert min(d) == min(expected) and max(d) == max(expected), (name, j, d, expected)
