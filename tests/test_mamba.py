"""`gated_scan`, `selective_scan` and `Mamba`: Mamba's selective scan in its recurrent form, on a scan whose decay changes per frame.

Stream vs offline cannot catch an error common to both sides (a decay applied one frame late, a wrong discretisation), so each
layer is pinned against an independent reference: the recurrence written frame by frame, and mamba_ssm's slow path written out
(its two-sided conv with the tail dropped, the loop of `selective_scan_ref`).
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import Mamba, export_for_streaming, gated_scan, linear_scan, selective_scan, streamize
from streamization.ops.gated_scan import gated_scan_packed

f64 = torch.float64


def scan_reference(x, la, dim):
    """s_j = exp(la_j) s_{j-1} + x_j, frame by frame."""
    x, la = x.movedim(dim, 0), la.movedim(dim, 0)
    s, out = torch.zeros_like(x[0]), []
    for j in range(x.shape[0]):
        s = torch.exp(la[j]) * s + x[j]
        out.append(s)
    return torch.stack(out).movedim(0, dim)


def _xla(*shape, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=f64), -scale * torch.rand(*shape, generator=g, dtype=f64)


@pytest.mark.parametrize("dim", [1, -1, -3, 0])
def test_gated_scan_equals_the_recurrence(dim):
    x, la = _xla(5, 70, 3, 4)
    torch.testing.assert_close(gated_scan(x, la, dim), scan_reference(x, la, dim), rtol=1e-12, atol=1e-12)


def test_gated_scan_is_stable_where_the_closed_form_overflows():
    """exp(-sum la) passes 1e300 within a few frames here; the associative scan only forms products of decays."""
    x, la = _xla(2, 2000, 3, scale=50.0)
    y = gated_scan(x, la, 1)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, scan_reference(x, la, 1), rtol=1e-12, atol=1e-12)


def test_gated_scan_reduces_to_cumsum_and_linear_scan():
    x, _ = _xla(3, 50, 4)
    torch.testing.assert_close(gated_scan(x, torch.zeros_like(x), 1), torch.cumsum(x, 1), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(gated_scan(x, torch.full_like(x, math.log(0.9)), 1), linear_scan(x, 0.9, 1), rtol=1e-12, atol=1e-12)


def test_gated_scan_gradient():
    x, la = _xla(2, 11, 3)
    assert torch.autograd.gradcheck(lambda a, b: gated_scan(a, b, 1), (x.requires_grad_(), la.requires_grad_()))


def test_gated_scan_short_and_invalid_inputs():
    x, la = _xla(2, 1, 3)
    assert gated_scan(x[:, :0], la[:, :0], 1).shape == (2, 0, 3)
    torch.testing.assert_close(gated_scan(x, la, 1), x)
    with pytest.raises(RuntimeError):                                      # no broadcasting: expand first
        gated_scan(x, la[:1], 1)
    with pytest.raises(ValueError, match="stacked along dim 0"):
        gated_scan_packed(torch.randn(3, 4, 5), 1)
    with pytest.raises(TypeError, match="floating-point"):
        gated_scan(torch.ones(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long), 1)


def selective_scan_reference(u, delta, A, B, C, D, z, delta_bias):
    """mamba_ssm's `selective_scan_ref` (delta_softplus=True) in (B, L, E) layout, frame by frame."""
    delta = F.softplus(delta + delta_bias)
    h, ys = torch.zeros(u.shape[0], u.shape[2], A.shape[1], dtype=u.dtype), []
    for i in range(u.shape[1]):
        h = torch.exp(delta[:, i, :, None] * A) * h + (delta[:, i] * u[:, i])[..., None] * B[:, i, None, :]
        ys.append((h * C[:, i, None, :]).sum(-1))
    return (torch.stack(ys, 1) + u * D) * F.silu(z)


def test_selective_scan_equals_the_reference_loop():
    g = torch.Generator().manual_seed(0)
    b, L, E, N = 2, 60, 6, 5
    u, delta, z = (torch.randn(b, L, E, generator=g, dtype=f64) for _ in range(3))
    B, C = torch.randn(b, L, N, generator=g, dtype=f64), torch.randn(b, L, N, generator=g, dtype=f64)
    A = -torch.arange(1, N + 1, dtype=f64).repeat(E, 1)
    D, bias = torch.randn(E, generator=g, dtype=f64), torch.randn(E, generator=g, dtype=f64)
    y = selective_scan(u, delta, A, B, C, D, z=z, delta_bias=bias, delta_softplus=True)
    torch.testing.assert_close(y, selective_scan_reference(u, delta, A, B, C, D, z, bias), rtol=1e-12, atol=1e-12)


def module_reference(m, x):
    """mamba_ssm.Mamba's slow path written out: the conv padded on both sides with the tail dropped, then the scan loop."""
    L, E, N, R = x.shape[1], m.d_inner, m.d_state, m.dt_rank
    xz = m.in_proj(x)
    u, z = xz[..., :E], xz[..., E:]
    u = F.silu(m.conv1d(u.transpose(1, 2))[..., :L]).transpose(1, 2)
    dbc = m.x_proj(u)
    dt = F.linear(dbc[..., :R], m.dt_proj.weight)
    y = selective_scan_reference(u, dt, -torch.exp(m.A_log), dbc[..., R:R + N], dbc[..., R + N:], m.D, z, m.dt_proj.bias)
    return m.out_proj(y)


def _mamba(seed=0, **kw):
    torch.manual_seed(seed)
    m = Mamba(**{"d_model": 8, "d_state": 4, "d_conv": 4, **kw})
    with torch.no_grad():                         # move off the initialisation (D = 1, A = -(1..N) for every channel)
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m.eval()


@pytest.mark.parametrize("kw", [{}, {"d_conv": 2, "expand": 1}, {"dt_rank": 3, "bias": True, "conv_bias": False}])
def test_module_equals_mamba_ssms_slow_path(kw):
    m = _mamba(**kw).double()
    x = torch.randn(2, 40, 8, dtype=f64)
    torch.testing.assert_close(m(x), module_reference(m, x), rtol=1e-10, atol=1e-12)


def test_module_parameters_follow_mamba_ssm():
    """Names and shapes of mamba_ssm.Mamba(d_model=16, d_state=8, d_conv=4), so its state dict loads."""
    shapes = {n: tuple(p.shape) for n, p in Mamba(16, d_state=8, d_conv=4, layer_idx=0).named_parameters()}
    assert shapes == {"in_proj.weight": (64, 16), "conv1d.weight": (32, 1, 4), "conv1d.bias": (32,), "x_proj.weight": (17, 32),
                      "dt_proj.weight": (32, 1), "dt_proj.bias": (32,), "A_log": (32, 8), "D": (32,), "out_proj.weight": (16, 32)}


def test_initialisation_follows_mamba_ssm():
    m = Mamba(16, d_state=8, dt_min=0.01, dt_max=0.05)
    torch.testing.assert_close(-torch.exp(m.A_log), -torch.arange(1.0, 9.0).repeat(32, 1))
    dt = F.softplus(m.dt_proj.bias)
    assert (dt >= 0.01 - 1e-6).all() and (dt <= 0.05 + 1e-6).all()
    assert torch.equal(m.D, torch.ones(32))


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("kw", [{}, {"d_conv": 1}, {"d_conv": 3, "expand": 1}])
def test_module_streams_exactly_with_no_delay(batch, kw):
    m = _mamba(**kw)
    x = torch.randn(batch, 50, 8)
    res, _ = assert_streams_equal(m, x, time_dim=1)
    assert res.min_hop == 1
    run = res.runner()
    assert [run.feed(x[:, i:i + 1].double()).shape[1] for i in range(5)] == [1] * 5


def test_exported_module_streams_exactly():
    m, x = _mamba(), torch.randn(2, 40, 8)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


def test_the_state_is_fixed_whatever_the_length():
    """One frame of h (d_inner x d_state) and the d_conv - 1 input frames of the conv, for a short and a long example."""
    m = _mamba()
    sizes = []
    for T in (20, 300):
        res = streamize(torch.fx.symbolic_trace(m), torch.randn(1, T, 8), 1)
        sizes.append(sorted((s.max_frames, s.frame_numel) for s in res.state_specs if s.max_frames > 0))
    assert sizes[0] == sizes[1] == sorted([(1, m.d_inner * m.d_state), (m.d_conv - 1, m.d_inner)])


def test_a_decay_that_waits_for_lookahead_streams_exactly():
    """The pair reaches the op through `torch.stack`, so a decay computed one frame ahead (a centred pool) makes the input wait
    in a delay line instead of being scanned against the wrong frame."""
    class M(nn.Module):
        def forward(self, x):                                        # (B, C, T)
            return gated_scan(x, -F.softplus(F.avg_pool1d(x, 3, 1, 1)), -1)
    res, _ = assert_streams_equal(M(), torch.randn(2, 3, 40))
    assert any(s.role == "sync" for s in res.state_specs)


def test_mamba_ssms_tail_dropping_conv_streams_without_delay():
    """mamba_ssm's short conv, both sides padded and cut back with `[..., :seqlen]`, streams like the left-padded one
    `Mamba` uses: the dropped tail is exactly the frames its right padding brings at flush, so nothing is held."""
    class Tail(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, 4, 4, padding=3, groups=4)

        def forward(self, x):
            seqlen = x.shape[-1]
            return self.conv(x)[..., :seqlen]

    class Left(Tail):
        def forward(self, x):
            return F.conv1d(F.pad(x, (3, 0)), self.conv.weight, self.conv.bias, groups=4)

    x = torch.randn(2, 4, 30)
    for model in (Tail(), Left()):
        res, _ = assert_streams_equal(model, x)
        run = res.runner()
        assert [run.feed(x[..., i:i + 1].double()).shape[-1] for i in range(5)] == [1] * 5
        assert [(s.role, s.max_frames) for s in res.state_specs if s.max_frames] == [("fifo", 3)]


def test_quantized_mamba_streams_within_a_quantization_step():
    """PT2E int8: a single chunk is bit-exact with the quantized offline model. A chunking changes the order in which the scan
    adds (the offline associative scan pairs frames differently from the stream), so a quantize downstream may in principle
    flip a rounding; the bound is two of the largest quantization steps (none flipped on these inputs when this was written)."""
    pytest.importorskip("torchao")
    from model_zoo import by_name
    from pt2e_quantizer import StaticInt8Quantizer
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    entry = by_name("mamba_narrowband")
    x = entry.example_input()
    p = prepare_pt2e(export_for_streaming(entry.build(), x, entry.time_dim), StaticInt8Quantizer(backend_like=True))
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        p(torch.randn(x.shape, generator=g))
    q = convert_pt2e(p)
    res = streamize(q, x, entry.time_dim)
    step = max(float(n.args[1]) for n in q.graph.nodes
               if n.op == "call_function" and "quantize_per_tensor" in str(n.target) and "dequantize" not in str(n.target))
    for s in range(3):
        xi = torch.randn(x.shape, generator=torch.Generator().manual_seed(10 + s))
        ref = q(xi)
        assert torch.equal(res.runner().run(xi, hop=xi.shape[entry.time_dim]), ref)
        for hop in (1, 2, 7):
            assert (res.runner().run(xi, hop=hop) - ref).abs().max() <= 2 * step
