"""torch.export graphs: the ATen handler pack, export scaffolding, and hand-built q/dq graphs.

The torchao PT2E flow itself (prepare_pt2e / convert_pt2e, observers) is in test_pt2e.py;
everything here runs on torch alone.
"""
import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal
from model_zoo import ZOO, ZooUnavailable
from streamization import Kind, StreamizationError, UnsupportedOpError, export_for_streaming, streamize
from streamization.export import normalize_exported
from streamization.runner import verify_equivalence

import torch.ao.quantization.fx._decomposed  # noqa: F401  registers torch.ops.quantized_decomposed

qd = torch.ops.quantized_decomposed

# torch.export writes these with the sequence length baked in, so no streaming is possible
# (an nn.GRU / LSTM used to be one: export_for_streaming now exports it as an opaque op, rnn_ops.py)
_EXPORT_BAKES_LENGTH = {}


def _entries(errors: bool):
    return [e for e in ZOO if not e.tags & {"pretrained", "no_export"} and (e.expect_error is not None) == errors]


def _export(entry):
    """Export in the entry's check dtype: export bakes dtypes into the graph (an RNN's zero h0),
    so converting the exported graph afterwards is not the same model."""
    try:
        m = entry.build()
    except ZooUnavailable as e:
        pytest.skip(str(e))
    x = entry.example_input()
    if entry.dtype is not None:
        m, x = m.to(entry.dtype), x.to(entry.dtype)
    return export_for_streaming(m, x, entry.time_dim, entry.batch_dim), x


@pytest.mark.parametrize("entry", _entries(errors=False), ids=lambda e: e.name)
def test_exported_zoo_model_streams_exactly(entry):
    if entry.name in _EXPORT_BAKES_LENGTH:
        pytest.xfail(_EXPORT_BAKES_LENGTH[entry.name])
    gm, x = _export(entry)
    _, err = assert_streams_equal(gm, x, time_dim=entry.time_dim, batch_dim=entry.batch_dim, hops=entry.hops,
                                  length_step=entry.length_step, n_random=1, gm=gm, dtype=None)
    assert err < 1e-4, err


@pytest.mark.parametrize("entry", _entries(errors=True), ids=lambda e: e.name)
def test_exported_zoo_model_errors(entry):
    gm, x = _export(entry)
    with pytest.raises(entry.expect_error):
        streamize(gm, x, entry.time_dim, batch_dim=entry.batch_dim)


# --------------------------------------------------------------------------------------
# export scaffolding
# --------------------------------------------------------------------------------------


class _ConvRelu(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv1d(3, 4, 3, stride=2, padding=1)

    def forward(self, x):
        return torch.relu(self.c(x))


def _ep(m, x, t=-1):
    return torch.export.export(m, (x,), dynamic_shapes=({0: torch.export.Dim.AUTO, t % x.dim(): torch.export.Dim.AUTO},))


def test_exported_program_is_accepted_directly():
    m, x = _ConvRelu().eval(), torch.randn(2, 3, 32)
    res = streamize(_ep(m, x), x)
    assert verify_equivalence(m, res, x, hops=[1, 2, 5]) < 1e-5


def test_runtime_guard_is_stripped():
    """ep.module() asserts the exported input shapes at runtime; a chunk is shorter than any of them."""
    m, x = _ConvRelu().eval(), torch.randn(2, 3, 32)
    gm = _ep(m, x).module()                      # default: with the guard
    assert any(n.op == "call_module" and "guard" in n.target for n in gm.graph.nodes)
    clean = normalize_exported(gm)
    assert not any(n.op == "call_module" for n in clean.graph.nodes)
    res = streamize(gm, x)
    assert verify_equivalence(m, res, x, hops=[1]) < 1e-5


def test_output_structure_matches_offline():
    """The pytree codegen returns a bare tensor; the streaming graph must too, not a 1-tuple."""
    m, x = _ConvRelu().eval(), torch.randn(2, 3, 32)
    gm = export_for_streaming(m, x)
    res = streamize(gm, x)
    y, *_ = res.forward_gm(x[..., :8], *res.init_state())
    assert isinstance(y, torch.Tensor)


def test_tuple_output_structure_is_kept():
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3, padding=1)

        def forward(self, x):
            y = self.c(x)
            return y, {"relu": torch.relu(y)}

    m, x = Two().eval(), torch.randn(2, 2, 20)
    res = streamize(export_for_streaming(m, x), x)
    out, *_ = res.forward_gm(x[..., :5], *res.init_state())
    assert isinstance(out, tuple) and isinstance(out[1], dict) and set(out[1]) == {"relu"}
    assert verify_equivalence(m, res, x, hops=[1, 3]) < 1e-5


def test_original_graph_is_not_modified():
    m, x = _ConvRelu().eval(), torch.randn(2, 3, 32)
    gm = _ep(m, x).module()
    before = [n.name for n in gm.graph.nodes]
    streamize(gm, x)
    assert [n.name for n in gm.graph.nodes] == before


# --------------------------------------------------------------------------------------
# ATen argument forms
# --------------------------------------------------------------------------------------


def _kinds(gm, x, target, t=-1) -> list:
    res = streamize(gm, x, t)
    return [i.spec.kind for i in res.analysis.analysis.infos.values() if i.target == str(target)]


def _spec(gm, x, target, t=-1):
    res = streamize(gm, x, t)
    for info in res.analysis.analysis.infos.values():
        if info.target == str(target):
            return info.spec
    raise AssertionError(f"no {target} node")


def test_slice_with_int64_max_is_crop_head():
    class M(nn.Module):
        def forward(self, x):
            return x[:, :, 3:] * 2

    m, x = M(), torch.randn(2, 2, 20)
    gm = export_for_streaming(m, x)
    assert Kind.CROP_HEAD in _kinds(gm, x, torch.ops.aten.slice.Tensor)
    assert_streams_equal(gm, x, gm=gm)


def test_slice_on_other_dim_is_layout():
    class M(nn.Module):
        def forward(self, x):
            return x[:, 1:, :-2]

    m, x = M(), torch.randn(2, 3, 20)
    gm = export_for_streaming(m, x)
    kinds = _kinds(gm, x, torch.ops.aten.slice.Tensor)
    assert Kind.LAYOUT in kinds and Kind.CROP_TAIL in kinds
    assert_streams_equal(gm, x, gm=gm)


def test_select_on_time_is_rejected():
    class M(nn.Module):
        def forward(self, x):
            return x[:, :, 0]

    x = torch.randn(2, 3, 20)
    with pytest.raises(UnsupportedOpError, match="integer indexing"):
        streamize(export_for_streaming(M(), x), x)


def test_constant_pad_nd():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 2, 3)

        def forward(self, x):
            return self.c(torch.constant_pad_nd(x, [2, 0], 0.5))

    m, x = M().eval(), torch.randn(2, 2, 20)
    gm = export_for_streaming(m, x)
    assert _spec(gm, x, torch.ops.aten.constant_pad_nd.default).pad_value == 0.5
    assert_streams_equal(gm, x, gm=gm)


def test_empty_dim_list_reduces_over_time():
    class M(nn.Module):
        def forward(self, x):
            return x - torch.amax(x, dim=(), keepdim=True)

    x = torch.randn(2, 3, 20)
    with pytest.raises(UnsupportedOpError, match="reduction over all dims"):
        streamize(export_for_streaming(M(), x), x)


def test_unknown_aten_op_names_its_overload():
    class M(nn.Module):
        def forward(self, x):
            return torch.cummax(x, 1)[0]

    x = torch.randn(2, 3, 20)
    with pytest.raises(UnsupportedOpError, match=r"aten\.cummax\.default"):
        streamize(export_for_streaming(M(), x), x)


# --------------------------------------------------------------------------------------
# fixes to the Python-API handlers found on the way
# --------------------------------------------------------------------------------------


def test_functional_batch_norm_with_time_last():
    """F.batch_norm's [C] statistics used to be right-aligned onto the time axis."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("rm", torch.randn(4))
            self.register_buffer("rv", torch.rand(4) + 0.5)

        def forward(self, x):
            return F.batch_norm(x, self.rm, self.rv, None, None, False)

    assert_streams_equal(M(), torch.randn(2, 4, 20))


def test_functional_conv2d_same_padding():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3, 2, 3, 4))

        def forward(self, x):
            return F.conv2d(x, self.w, None, 1, "same")

    assert_streams_equal(M(), torch.randn(2, 2, 20, 7), time_dim=2)


# --------------------------------------------------------------------------------------
# quantize / dequantize ops, built by hand (no torchao)
# --------------------------------------------------------------------------------------


class _QConv(nn.Module):
    """q/dq around a conv, the way convert_pt2e writes a static-quantized conv."""

    def __init__(self, per_channel_axis=None):
        super().__init__()
        self.c = nn.Conv1d(3, 4, 3, padding=2)
        self.axis = per_channel_axis
        self.register_buffer("s", torch.rand(3) * 0.05 + 0.01)
        self.register_buffer("z", torch.zeros(3, dtype=torch.int64))

    def forward(self, x):
        if self.axis is None:
            q = qd.quantize_per_tensor(x, 0.02, 3, -128, 127, torch.int8)
            x = qd.dequantize_per_tensor(q, 0.02, 3, -128, 127, torch.int8)
        else:
            q = qd.quantize_per_channel(x, self.s, self.z, self.axis, -128, 127, torch.int8)
            x = qd.dequantize_per_channel(q, self.s, self.z, self.axis, -128, 127, torch.int8)
        y = self.c(x)
        q = qd.quantize_per_tensor(y, 0.05, 0, -128, 127, torch.int8)
        return qd.dequantize_per_tensor(q, 0.05, 0, -128, 127, torch.int8)


@pytest.mark.parametrize("axis", [None, 1], ids=["per_tensor", "per_channel"])
def test_hand_built_qdq_streams_exactly(axis):
    m, x = _QConv(axis).eval(), torch.randn(2, 3, 30)
    gm = export_for_streaming(m, x)
    _, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    assert err == 0.0


def test_per_channel_quantization_along_time_is_rejected():
    class M(nn.Module):
        def forward(self, x):
            s, z = torch.full((x.shape[-1],), 0.1), torch.zeros(x.shape[-1], dtype=torch.int64)
            return qd.quantize_per_channel(x, s, z, 2, -128, 127, torch.int8)

    x = torch.randn(2, 3, 20)
    with pytest.raises(StreamizationError):
        streamize(export_for_streaming(M(), x), x)


def test_dynamic_per_tensor_quantization_is_rejected():
    class M(nn.Module):
        def forward(self, x):
            s, z = qd.choose_qparams.tensor(x, -128, 127, 1e-7, torch.int8)
            q = qd.quantize_per_tensor.tensor(x, s, z, -128, 127, torch.int8)
            return qd.dequantize_per_tensor.tensor(q, s, z, -128, 127, torch.int8)

    x = torch.randn(2, 3, 20)
    with pytest.raises(UnsupportedOpError, match="dynamic per-tensor"):
        streamize(export_for_streaming(M(), x), x)


class _PerToken(nn.Module):
    def __init__(self, time_dim):
        super().__init__()
        self.t = time_dim
        self.lin = nn.Linear(6, 6)

    def forward(self, x):
        if self.t == 1:                    # (B, T, C): tokens are frames
            s, z = qd.choose_qparams_per_token_asymmetric(x, torch.int8)
            q = qd.quantize_per_token(x, s, z, -128, 127, torch.int8)
            x = qd.dequantize_per_token(q, s, z, -128, 127, torch.int8, torch.float32)
            return self.lin(x)
        s, z = qd.choose_qparams_per_token_asymmetric(x, torch.int8)       # (B, C, T): stats over time
        q = qd.quantize_per_token(x, s, z, -128, 127, torch.int8)
        return qd.dequantize_per_token(q, s, z, -128, 127, torch.int8, torch.float32)


def test_per_token_dynamic_quantization_streams_when_time_is_not_last():
    m, x = _PerToken(1).eval(), torch.randn(2, 20, 6)
    gm = export_for_streaming(m, x, time_dim=1)
    _, err = assert_streams_equal(gm, x, time_dim=1, gm=gm, dtype=None)
    assert err < 1e-6


def test_per_token_dynamic_quantization_over_time_is_rejected():
    x = torch.randn(2, 6, 20)
    with pytest.raises(UnsupportedOpError, match="per-token"):
        streamize(export_for_streaming(_PerToken(-1).eval(), x), x)


# --------------------------------------------------------------------------------------
# integer state: FIFOs hold the dequantize's input
# --------------------------------------------------------------------------------------


class _QThen(nn.Module):
    """quantize -> dequantize -> `op`, with the dequantize's qparams chosen per test."""

    def __init__(self, op, zp=3, scale=0.02, per_channel_zps=None):
        super().__init__()
        self.op, self.zp, self.scale = op, zp, scale
        if per_channel_zps is not None:
            self.register_buffer("s", torch.full((len(per_channel_zps),), scale))
            self.register_buffer("z", torch.tensor(per_channel_zps, dtype=torch.int64))
        self.per_channel = per_channel_zps is not None

    def forward(self, x):
        if self.per_channel:
            q = qd.quantize_per_channel(x, self.s, self.z, 1, -128, 127, torch.int8)
            return self.op(qd.dequantize_per_channel(q, self.s, self.z, 1, -128, 127, torch.int8))
        q = qd.quantize_per_tensor(x, self.scale, self.zp, -128, 127, torch.int8)
        return self.op(qd.dequantize_per_tensor(q, self.scale, self.zp, -128, 127, torch.int8))


def _fifo(res):
    return next(s for s in res.state_specs if s.role == "fifo")


@pytest.mark.parametrize("case, m, init", [
    ("conv_zero_pad", _QThen(nn.Conv1d(3, 3, 3, padding=2)), 3),                     # 0.0 -> zero point
    ("maxpool", _QThen(nn.MaxPool1d(3, stride=1, padding=1)), -128),                 # -inf -> quant_min
    ("pad_exact", _QThen(lambda x: F.pad(x, (2, 1), value=0.5), scale=0.25), 5),     # 0.5 = (5 - 3) * 0.25
], ids=lambda v: v if isinstance(v, str) else "")
def test_integer_state_padding_values(case, m, init):
    x = torch.randn(2, 3, 30)
    gm = export_for_streaming(m.eval(), x)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)       # includes the flush's right padding
    assert err < 1e-6
    st = _fifo(res)
    assert st.dtype == torch.int8 and st.init_value == init
    assert all(t.dtype == torch.int8 for t, s in zip(res.init_state(), res.state_specs) if s is st)


@pytest.mark.parametrize("case, m", [
    ("pad_not_representable", _QThen(lambda x: F.pad(x, (2, 0), value=0.3))),   # 15 * 0.02f != 0.3f
    ("per_channel_uneven_zero_points", _QThen(nn.Conv1d(3, 3, 3, padding=1), per_channel_zps=[0, 1, 2])),
], ids=lambda v: v if isinstance(v, str) else "")
def test_integer_state_falls_back_to_float(case, m):
    x = torch.randn(2, 3, 30)
    gm = export_for_streaming(m.eval(), x)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    assert err < 1e-6 and _fifo(res).dtype == torch.float32


def test_integer_state_per_channel_with_even_zero_points():
    m, x = _QThen(nn.Conv1d(3, 3, 3, padding=1), per_channel_zps=[2, 2, 2]).eval(), torch.randn(2, 3, 30)
    gm = export_for_streaming(m, x)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    assert err < 1e-6 and _fifo(res).dtype == torch.int8 and _fifo(res).init_value == 2


def test_integer_state_can_be_turned_off():
    m, x = _QThen(nn.Conv1d(3, 3, 3, padding=2)).eval(), torch.randn(2, 3, 30)
    gm = export_for_streaming(m, x)
    on, off = streamize(gm, x), streamize(gm, x, int_state=False)
    assert _fifo(on).dtype == torch.int8 and _fifo(off).dtype == torch.float32
    assert _fifo(on).bytes_max * 4 == _fifo(off).bytes_max
    assert torch.equal(on.runner().run(x, hop=4), off.runner().run(x, hop=4))
