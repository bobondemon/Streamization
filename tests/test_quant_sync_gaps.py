"""Integer state in SYNC delay lines and the dequantize decoder, gaps found alive by the per-mutant harness."""
from __future__ import annotations

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.ao.quantization.fx._decomposed  # noqa: F401  registers torch.ops.quantized_decomposed

from conftest import assert_streams_equal
from streamization import export_for_streaming, streamize

qd = torch.ops.quantized_decomposed
C, T = 3, 30
SCALE, ZP = 0.02, 3


def _dq(q):
    return qd.dequantize_per_tensor(q, SCALE, ZP, -128, 127, torch.int8)


class _Branches(nn.Module):
    """quantize -> three dequantize branches of different latency (identity, conv k=3, conv k=5) joined by `join`."""

    def __init__(self, join, const=False):
        super().__init__()
        self.c3 = nn.Conv1d(C, C, 3, padding=1)
        self.c5 = nn.Conv1d(C, C, 5, padding=2)
        self.join = join
        if const:
            self.register_buffer("mask", torch.tensor([[True], [False], [True]]))

    def forward(self, x):
        q = qd.quantize_per_tensor(x, SCALE, ZP, -128, 127, torch.int8)
        return self.join(self, _dq(q), self.c3(_dq(q)), self.c5(_dq(q)))


def _syncs(res):
    return {s.name.split("_sync_", 1)[1]: s for s in res.state_specs if s.role == "sync"}


def _check(model, x=None):
    x = torch.randn(2, C, T) if x is None else x
    gm = export_for_streaming(model.eval(), x)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    assert err < 1e-6
    return res


def test_sync_delay_line_of_a_dequantize_branch_holds_integers_and_a_conv_branch_floats():
    res = _check(_Branches(lambda m, a, b, c: a + b + c))
    syncs = _syncs(res)
    assert len(syncs) == 2
    ints = [s for s in syncs.values() if s.dtype == torch.int8]
    floats = [s for s in syncs.values() if s.dtype == torch.float32]
    assert len(ints) == 1 and len(floats) == 1
    assert ints[0].init_value == ZP and floats[0].init_value == 0.0
    assert all(t.dtype == s.dtype for t, s in zip(res.init_state(), res.state_specs) if s.role == "sync")


def test_sync_int_state_off_keeps_every_delay_line_float():
    x = torch.randn(2, C, T)
    gm = export_for_streaming(_Branches(lambda m, a, b, c: a + b + c).eval(), x)
    off = streamize(gm, x, int_state=False)
    assert all(s.dtype == torch.float32 for s in off.state_specs if s.role == "sync")
    on = streamize(gm, x)
    assert torch.equal(on.runner().run(x, hop=4), off.runner().run(x, hop=4))


def test_sync_skips_a_constant_input_that_comes_first():
    # torch.where(mask, a, b): the constant condition is the first input of the SYNC node
    res = _check(_Branches(lambda m, a, b, c: torch.where(m.mask, a + c, b), const=True))
    syncs = _syncs(res)
    assert syncs and any(s.dtype == torch.int8 for s in syncs.values())


# --- decoder_of -----------------------------------------------------------------------------------------------------
class _PerChannel(nn.Module):
    def __init__(self, ch, zps):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)
        self.register_buffer("s", torch.full((ch,), SCALE))
        self.register_buffer("z", torch.tensor(zps, dtype=torch.int64))

    def forward(self, x):
        q = qd.quantize_per_channel(x, self.s, self.z, 1, -128, 127, torch.int8)
        return self.conv(qd.dequantize_per_channel(q, self.s, self.z, 1, -128, 127, torch.int8))


def test_a_single_channel_per_channel_dequantize_decodes_to_integers():
    x = torch.randn(2, 1, T)
    gm = export_for_streaming(_PerChannel(1, [4]).eval(), x)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    fifo = next(s for s in res.state_specs if s.role == "fifo")
    assert err < 1e-6 and fifo.dtype == torch.int8 and fifo.init_value == 4


def test_qparams_stored_in_a_submodule_are_found():
    class Qp(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("s", torch.full((C,), SCALE))
            self.register_buffer("z", torch.full((C,), ZP, dtype=torch.int64))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.qp = Qp()
            self.conv = nn.Conv1d(C, C, 3, padding=1)

        def forward(self, x):
            q = qd.quantize_per_channel.default(x, self.qp.s, self.qp.z, 1, -128, 127, torch.int8)
            return self.conv(qd.dequantize_per_channel.default(q, self.qp.s, self.qp.z, 1, -128, 127, torch.int8))

    x = torch.randn(2, C, T)
    gm = fx.symbolic_trace(Net().eval())
    assert any(n.op == "get_attr" and "." in n.target for n in gm.graph.nodes)
    res, err = assert_streams_equal(gm, x, gm=gm, dtype=None)
    fifo = next(s for s in res.state_specs if s.role == "fifo")
    assert err < 1e-6 and fifo.dtype == torch.int8 and fifo.init_value == ZP


def test_forward_graph_hands_back_states_in_their_declared_dtype():
    """A delay line that holds integers must also write integers back, not the decoded floats it was fed."""
    x = torch.randn(2, C, T)
    gm = export_for_streaming(_Branches(lambda m, a, b, c: a + b + c).eval(), x)
    res = streamize(gm, x)
    out = res.forward_gm(x[..., :8], *res.init_state())
    new_states = out[1:]
    assert len(new_states) == len(res.state_specs)
    for s, v in zip(res.state_specs, new_states):
        assert v.dtype == s.dtype, (s.name, v.dtype, s.dtype)
    sync_int = next(v for s, v in zip(res.state_specs, new_states) if s.role == "sync" and s.dtype == torch.int8)
    assert sync_int.shape[-1] > 0 and sync_int.min() >= -128 and sync_int.max() <= 127
