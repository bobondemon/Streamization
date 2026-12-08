"""`retention` / `MultiScaleRetention`: RetNet retention in its recurrent form, one `linear_scan` per head.

Stream vs offline cannot catch an error common to both sides (a wrong normalisation, a decay applied to the wrong head), so the
function is pinned against two independent references: the recurrence written frame by frame, and RetNet's parallel form with
its decay matrix D_ij = gamma^(i-j) / sqrt(sum_{m <= i} gamma^m). The module is pinned against a hand-written forward.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from streamization import MultiScaleRetention, StreamizationError, export_for_streaming, retention, streamize

DECAYS = [1 - 2 ** -d for d in (4, 5, 9, 10)]       # online SpatialNet's: effective lengths 16, 32, 512 and 1024 frames


def recurrent_reference(q, k, v, decays, normalize=True):
    """Frame by frame: S_i = g S_{i-1} + k_i v_i^T, n_i = g n_{i-1} + 1, o_i = q_i S_i / sqrt(n_i)."""
    B, H, T, Dk = q.shape
    out = torch.zeros(B, H, T, v.shape[-1], dtype=q.dtype)
    for h, g in enumerate(decays):
        S, n = torch.zeros(B, Dk, v.shape[-1], dtype=q.dtype), 0.0
        for i in range(T):
            S = g * S + k[:, h, i, :, None] * v[:, h, i, None, :]
            n = g * n + 1
            out[:, h, i] = (q[:, h, i, :, None] * S).sum(-2) / (n ** 0.5 if normalize else 1.0)
    return out


def parallel_reference(q, k, v, decays):
    """RetNet's parallel form: ((q k^T) * D) v, D_ij = g^(i-j) / sqrt(sum_{m <= i} g^m) for j <= i, else 0."""
    T = q.shape[-2]
    i = torch.arange(T, dtype=q.dtype)
    lag = i[:, None] - i[None, :]
    D = torch.stack([torch.where(lag >= 0, torch.tensor(g, dtype=q.dtype) ** lag.clamp(min=0), torch.zeros(()))
                     for g in decays])                                          # (H, T, T)
    D = D / D.sum(-1, keepdim=True).sqrt()
    return ((q @ k.transpose(-1, -2)) * D) @ v


def _qkv(B=2, H=4, T=50, Dk=3, Dv=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, H, T, Dk, generator=g, dtype=torch.float64), torch.randn(B, H, T, Dk, generator=g, dtype=torch.float64),
            torch.randn(B, H, T, Dv, generator=g, dtype=torch.float64))


@pytest.mark.parametrize("decays", [DECAYS, [0.5, 0.9, 0.99, 1.0]])
def test_retention_equals_the_recurrence_and_the_parallel_form(decays):
    q, k, v = _qkv()
    y = retention(q, k, v, decays)
    torch.testing.assert_close(y, recurrent_reference(q, k, v, decays), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(y, parallel_reference(q, k, v, decays), rtol=1e-12, atol=1e-12)


def test_without_normalization_it_is_the_plain_decayed_sum():
    q, k, v = _qkv()
    torch.testing.assert_close(retention(q, k, v, DECAYS, normalize=False), recurrent_reference(q, k, v, DECAYS, normalize=False),
                               rtol=1e-12, atol=1e-12)


def test_each_head_uses_its_own_decay():
    """Swapping two decays swaps exactly those heads' outputs."""
    q, k, v = _qkv()
    a = retention(q, k, v, DECAYS)
    b = retention(q, k, v, [DECAYS[1], DECAYS[0], *DECAYS[2:]])
    torch.testing.assert_close(a[:, 2:], b[:, 2:])
    assert not torch.allclose(a[:, 0], b[:, 0])
    torch.testing.assert_close(retention(q[:, :1], k[:, :1], v[:, :1], [DECAYS[1]]), b[:, :1])


def test_leading_dims_are_free_and_time_is_dim_minus_2():
    q, k, v = _qkv(B=6)
    y = retention(q.view(2, 3, 4, 50, 3), k.view(2, 3, 4, 50, 3), v.view(2, 3, 4, 50, 5), DECAYS)
    torch.testing.assert_close(y.reshape(6, 4, 50, 5), retention(q, k, v, DECAYS))


def module_reference(m, x):
    """The layer's forward written out: projections, retention (parallel form), RMSNorm per head, silu gate."""
    B, T, _ = x.shape
    H, Dk, Dv = m.num_heads, m.key_dim, m.head_dim
    q = m.q_proj(x).view(B, T, H, Dk).transpose(1, 2)
    k = q if m.share_qk else (m.k_proj(x) * Dk ** -0.5).view(B, T, H, Dk).transpose(1, 2)
    v = m.v_proj(x).view(B, T, H, Dv).transpose(1, 2)
    o = parallel_reference(q, k, v, m.decays)
    o = o / (o.pow(2).mean(-1, keepdim=True) + m.eps).sqrt()
    return m.out_proj(F.silu(m.g_proj(x)) * o.transpose(1, 2).reshape(B, T, H * Dv))


@pytest.mark.parametrize("share_qk", [False, True])
@pytest.mark.parametrize("value_factor", [1, 2])
def test_module_equals_a_hand_written_reference(share_qk, value_factor):
    torch.manual_seed(0)
    m = MultiScaleRetention(8, 4, DECAYS, value_factor=value_factor, share_qk=share_qk).double().eval()
    x = torch.randn(2, 40, 8, dtype=torch.float64)
    torch.testing.assert_close(m(x), module_reference(m, x), rtol=1e-10, atol=1e-12)


def test_module_parameters_follow_the_retnet_names():
    """So a RetNet / NBSS MultiScaleRetention state dict loads (its weights then compute the recurrent form)."""
    names = {n for n, _ in MultiScaleRetention(8, 2, [0.9, 0.99]).named_parameters()}
    assert names == {"q_proj.weight", "k_proj.weight", "v_proj.weight", "g_proj.weight", "out_proj.weight"}
    assert "k_proj.weight" not in {n for n, _ in MultiScaleRetention(8, 2, [0.9, 0.99], share_qk=True).named_parameters()}


@pytest.mark.parametrize("kw,match", [
    (dict(embed_dim=6, num_heads=4, decays=DECAYS), "divisible"),
    (dict(embed_dim=8, num_heads=4, decays=DECAYS[:3]), "one decay per head"),
    (dict(embed_dim=8, num_heads=2, decays=[0.9, 1.5]), r"in \(0, 1\]"),
    (dict(embed_dim=8, num_heads=2, decays=[0.0, 0.9]), r"in \(0, 1\]"),
])
def test_invalid_arguments_are_refused_at_construction(kw, match):
    with pytest.raises(ValueError, match=match):
        MultiScaleRetention(**kw)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("share_qk", [False, True])
def test_module_streams_exactly(batch, share_qk):
    torch.manual_seed(1)
    m = MultiScaleRetention(8, 4, DECAYS, share_qk=share_qk).eval()
    res, _ = assert_streams_equal(m, torch.randn(batch, 60, 8), time_dim=1)
    assert res.min_hop == 1


def test_a_decay_of_one_streams_exactly():
    """gamma = 1 is a plain running sum (`cumsum`): no forgetting, still one accumulator frame."""
    torch.manual_seed(1)
    assert_streams_equal(MultiScaleRetention(4, 2, [1.0, 0.9]).eval(), torch.randn(2, 50, 4), time_dim=1)


def test_exported_module_streams_exactly():
    torch.manual_seed(1)
    m, x = MultiScaleRetention(8, 4, DECAYS).eval(), torch.randn(2, 40, 8)
    assert_streams_equal(m, x, time_dim=1, gm=export_for_streaming(m, x, time_dim=1), dtype=torch.float32)


def test_the_state_is_fixed_whatever_the_length():
    """Two accumulator frames per head (S flattened, and n), the same for a short and a long example: the whole past in a
    fixed-size state, which is what the softmax of attention prevents."""
    torch.manual_seed(2)
    m = MultiScaleRetention(8, 4, DECAYS).eval()
    short = streamize(torch.fx.symbolic_trace(m), torch.randn(1, 30, 8), 1)
    long = streamize(torch.fx.symbolic_trace(m), torch.randn(1, 300, 8), 1)
    sizes = sorted((s.max_frames, s.frame_numel) for s in long.state_specs)
    assert sizes == sorted((s.max_frames, s.frame_numel) for s in short.state_specs)
    assert sizes == sorted([(1, m.key_dim * m.head_dim)] * 4 + [(1, 1)] * 4)


def test_the_parallel_form_stays_refused():
    """Written with its T x T decay matrix, retention pairs every frame with every other: refused, not rewritten."""
    class Parallel(nn.Module):
        def forward(self, x):                                  # (B, T, C)
            return parallel_reference(x.unsqueeze(1), x.unsqueeze(1), x.unsqueeze(1), [0.9]).squeeze(1)
    with pytest.raises(StreamizationError, match="entangled"):
        streamize(Parallel().eval(), torch.randn(2, 30, 4), time_dim=1)


def test_quantized_retention_streams_within_a_quantization_step():
    """PT2E int8 around every linear: a single chunk is bit-exact with the quantized offline model; a chunking may flip a
    rounding, since the offline `linear_scan` sums in blocks and the stream frame by frame (float32 differences of ~1e-7 that
    a quantize downstream can turn into one step), so it is pinned to within two of the largest quantization steps."""
    pytest.importorskip("torchao")
    from model_zoo import by_name
    from pt2e_quantizer import StaticInt8Quantizer
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    entry = by_name("retention_narrowband")
    x = entry.example_input()
    p = prepare_pt2e(export_for_streaming(entry.build(), x, entry.time_dim), StaticInt8Quantizer(backend_like=True))
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        p(torch.randn(x.shape, generator=g))
    q = convert_pt2e(p)
    ref, res = q(x), streamize(q, x, entry.time_dim)
    assert torch.equal(res.runner().run(x, hop=x.shape[entry.time_dim]), ref)
    step = max(float(n.args[1]) for n in q.graph.nodes
               if n.op == "call_function" and "quantize_per_tensor" in str(n.target) and "dequantize" not in str(n.target))
    for hop in (1, 2, 7):
        assert (res.runner().run(x, hop=hop) - ref).abs().max() <= 2 * step
