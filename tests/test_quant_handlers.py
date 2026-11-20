"""Handler-level tests for the quantization ops that test_export / test_pt2e never reach.

Mutation testing of `registry/handlers/quant.py` left the torchao affine ops, per-token choose_qparams, the
dynamic / group-wise rejections and the observer / FakeQuantize module handlers without a killing test: the
PT2E tests only produce the per-tensor / per-channel q/dq pairs.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from conftest import assert_streams_equal
from streamization import StreamizationError, streamize

C, T = 4, 24
tao = pytest.importorskip("torchao")
ao = torch.ops.torchao
qd = torch.ops.quantized_decomposed


def _export(model, x):
    from streamization import export_for_streaming
    return export_for_streaming(model.eval(), x, -1, 0)


def _stream(model, x):
    gm = _export(model, x)
    return assert_streams_equal(gm, x, gm=gm, dtype=None, atol=1e-5)


def _reject(model, x, match):
    with pytest.raises(StreamizationError, match=match) as e:
        streamize(_export(model, x), x, -1, batch_dim=0)
    assert e.value.node


@pytest.fixture(autouse=True)
def _torchao_ops_registered():
    """The torchao ops register only if torchao was imported before the registry was first installed (importing it
    costs most of a second, so streamization does not). Whatever ran earlier in the session decides that, so register
    them here, inside `scoped()` so that nothing leaks."""
    from streamization.registry import REGISTRY, scoped
    from streamization.registry.handlers import quant
    from streamization.registry.handlers.aten import overloads
    import torchao.quantization.quant_primitives  # noqa: F401 -- defines the torchao::*_affine ops
    with scoped():
        for names, block_pos in ((["quantize_affine", "dequantize_affine"], 1), (["choose_qparams_affine"], 2)):
            for name in names:
                ops = overloads(name, torch.ops.torchao)
                assert ops, f"torch.ops.torchao.{name} has no overloads"
                for op in ops:
                    REGISTRY.function(op, quant._affine(block_pos))
                    assert REGISTRY.lookup_function(op) is not None, f"{op} did not register"
        yield


class _Pre(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.f = f

    def forward(self, x):
        return self.f(self.conv(x))


def _affine_dynamic(block):
    """choose_qparams -> quantize -> dequantize with one (scale, zero_point) per block of `block_size`."""
    def f(x):
        s, z = ao.choose_qparams_affine(x, "SYMMETRIC", block, torch.int8, -128, 127, 1e-6, torch.float32, torch.int32)
        q = ao.quantize_affine(x, block, s, z, torch.int8, -128, 127)
        return ao.dequantize_affine(q, block, s, z, torch.int8, -128, 127)
    return f


# (No positive streaming test for a per-frame block: torchao's reference quantize_affine fails on the zero-length
# chunk that `flush` feeds -- its empty zero_point becomes None and `x + None` raises -- before streamization is
# involved. Only the analysis side, which accepts block_size[time] == 1, is therefore testable here.)
def test_affine_quantization_with_one_block_per_frame_is_accepted_by_the_analysis():
    gm = _export(_Pre(_affine_dynamic((1, C, 1))), torch.randn(2, C, T))
    try:
        streamize(gm, torch.randn(2, C, T), -1, batch_dim=0)
    except StreamizationError as e:
        assert "blocks span" not in str(e), e          # the handler must not reject it
    except Exception:                                  # noqa: BLE001 -- the stream trips over torchao, not a handler
        pass


@pytest.mark.parametrize("block", [(1, C, T), (1, C, 2)], ids=["whole_time", "partial_time"])
def test_affine_quantization_with_blocks_spanning_time_is_rejected_by_name(block):
    _reject(_Pre(_affine_dynamic(block)), torch.randn(2, C, T), "blocks span the time axis")


def _per_token(x):                         # [B, T, C] -> statistics over the last dim, per token
    s, z = qd.choose_qparams_per_token_asymmetric(x, torch.int8)
    q = qd.quantize_per_token(x, s, z, -128, 127, torch.int8)
    return qd.dequantize_per_token(q, s, z, -128, 127, torch.int8, torch.float32)


class _Tokens(nn.Module):
    def __init__(self, f=_per_token):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.f = f

    def forward(self, x):
        return self.f(self.conv(x).transpose(1, 2)).transpose(1, 2)


def test_per_token_dynamic_quantization_streams_exactly():
    torch.manual_seed(1)
    _stream(_Tokens(), torch.randn(2, C, T))


def test_per_token_quantization_reducing_over_time_is_rejected_by_name():
    _reject(_Pre(_per_token), torch.randn(2, C, T), "last dim, which is the time axis")   # [B, C, T]: last dim is time


def test_dynamic_per_tensor_quantization_is_rejected_by_name():
    def f(x):
        s, z = qd.choose_qparams.tensor(x, -128, 127, 1e-6, torch.int8)
        return x * s
    _reject(_Pre(f), torch.randn(2, C, T), "dynamic per-tensor")


# --- observer / FakeQuantize modules left in an eager fx graph --------------------------------------------------
from torch.ao.quantization import FakeQuantize, MinMaxObserver, MovingAverageMinMaxObserver  # noqa: E402
from torch.ao.quantization.observer import PerChannelMinMaxObserver  # noqa: E402


class _WithModule(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.mod = mod

    def forward(self, x):
        return self.mod(self.conv(x))


def _trace_with_leaves(model, *leaf_types):
    class Tracer(torch.fx.Tracer):
        def is_leaf_module(self, m, name):
            return isinstance(m, leaf_types) or super().is_leaf_module(m, name)
    return torch.fx.GraphModule(model, Tracer().trace(model))


def test_min_max_observer_is_an_identity_that_streams_exactly():
    model = _WithModule(MinMaxObserver()).eval()
    gm = _trace_with_leaves(model, MinMaxObserver)
    assert_streams_equal(model, torch.randn(2, C, T), gm=gm)


def test_per_channel_observer_on_a_channel_axis_streams_exactly():
    model = _WithModule(PerChannelMinMaxObserver(ch_axis=1)).eval()
    gm = _trace_with_leaves(model, PerChannelMinMaxObserver)
    assert_streams_equal(model, torch.randn(2, C, T), gm=gm)


def test_moving_average_observer_is_rejected_with_its_reason():
    model = _WithModule(MovingAverageMinMaxObserver()).eval()
    gm = _trace_with_leaves(model, MovingAverageMinMaxObserver)
    with pytest.raises(StreamizationError, match="moving-average observer weights each call equally") as e:
        streamize(gm, torch.randn(2, C, T), -1, batch_dim=0)
    assert e.value.node


def test_observer_unknown_to_the_table_is_rejected_by_name():
    class Odd(MinMaxObserver):
        pass
    model = _WithModule(Odd()).eval()
    gm = _trace_with_leaves(model, Odd)
    with pytest.raises(StreamizationError, match="Odd is not known to be chunk-invariant"):
        streamize(gm, torch.randn(2, C, T), -1, batch_dim=0)


def test_fake_quantize_with_its_observer_enabled_is_rejected_then_accepted_once_disabled():
    fq = FakeQuantize(MinMaxObserver, quant_min=-128, quant_max=127, dtype=torch.qint8)
    model = _WithModule(fq).eval()
    gm = _trace_with_leaves(model, FakeQuantize)
    x = torch.randn(2, C, T)
    with pytest.raises(StreamizationError, match="observer enabled") as e:
        streamize(gm, x, -1, batch_dim=0)
    assert e.value.node
    fq.disable_observer()
    model(x)                                             # settle the qparams on the calibration data
    assert_streams_equal(model, x, gm=gm, atol=1e-6)
