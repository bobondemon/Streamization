"""export_for_streaming exports RNNs as opaque streamization:: ops: dynamic length, same values, same gradients."""
import copy

import pytest
import torch
import torch.nn as nn

from streamization import export_for_streaming, rnn_ops_to_aten
from streamization.rnn_ops import OPAQUE_RNN_OPS

_CASES = [(nn.GRU, False, True), (nn.GRU, True, False), (nn.LSTM, False, False), (nn.LSTM, True, True),
          (nn.RNN, False, True)]


class _RNNThenFold(nn.Module):
    """An RNN, then a reshape whose size uses the length -- what torch.export used to bake in."""

    def __init__(self, cls, bidirectional, batch_first):
        super().__init__()
        self.rnn = cls(3, 4, num_layers=2, bidirectional=bidirectional, batch_first=batch_first)
        self.batch_first = batch_first

    def forward(self, x):                               # (B, T, 3) or (T, B, 3)
        y, _ = self.rnn(x)
        return y.reshape(x.shape[0] * x.shape[1], -1)


def _ids(case):
    cls, bi, bf = case
    return f"{cls.__name__}-{'bi' if bi else 'uni'}-{'bf' if bf else 'tf'}"


@pytest.mark.parametrize("case", _CASES, ids=_ids)
def test_exported_rnn_keeps_a_dynamic_length(case):
    cls, bi, bf = case
    torch.manual_seed(0)
    m = _RNNThenFold(cls, bi, bf).eval()
    t = 1 if bf else 0
    x = torch.randn(2, 20, 3) if bf else torch.randn(20, 2, 3)
    gm = export_for_streaming(m, x, time_dim=t, batch_dim=1 - t)
    assert any(n.op == "call_function" and n.target in OPAQUE_RNN_OPS for n in gm.graph.nodes)
    longer = torch.randn(3, 37, 3) if bf else torch.randn(37, 3, 3)
    with torch.no_grad():
        ref = m(longer)
        assert torch.allclose(gm(longer), ref, atol=1e-6)
        assert torch.allclose(rnn_ops_to_aten(copy.deepcopy(gm))(longer), ref, atol=1e-6)


@pytest.mark.parametrize("case", _CASES, ids=_ids)
def test_gradients_match_the_module(case):
    """The backward (a recompute of the ATen op under autograd) gives nn.RNNBase's gradients: QAT trains through it."""
    cls, bi, bf = case
    torch.manual_seed(0)
    m = _RNNThenFold(cls, bi, bf).train()
    x = torch.randn(2, 20, 3) if bf else torch.randn(20, 2, 3)
    gm = export_for_streaming(m, x, time_dim=1 if bf else 0, batch_dim=0 if bf else 1)
    assert not any("lifted_tensor" in str(n.target) for n in gm.graph.nodes)   # the parameters, not copies
    grads = []
    for model in (m, gm):
        xi = x.clone().requires_grad_(True)
        model.zero_grad()
        model(xi).pow(2).sum().backward()
        grads.append({"input": xi.grad, **{k: p.grad for k, p in model.named_parameters()}})
    assert grads[0].keys() == grads[1].keys()
    for k in grads[0]:
        assert torch.allclose(grads[0][k], grads[1][k], atol=1e-5), (k, (grads[0][k] - grads[1][k]).abs().max())


@pytest.mark.parametrize("cls", [nn.GRU, nn.LSTM, nn.RNN], ids=lambda c: c.__name__)
def test_initial_state_with_the_wrong_batch_is_an_error_not_a_crash(cls):
    """The batch probe of `streamize` feeds batch + 1 to a graph whose h0 was baked at batch 1; on Linux the ATen
    kernel aborts the process on that mismatch, so the opaque op must raise first."""
    rnn = cls(3, 4, batch_first=True).eval()
    x, h = torch.randn(2, 20, 3), torch.zeros(1, 1, 4)           # input batch 2, state batch 1
    op = {nn.GRU: torch.ops.streamization.gru, nn.LSTM: torch.ops.streamization.lstm, nn.RNN: torch.ops.streamization.rnn_tanh}[cls]
    hx = [h, h] if cls is nn.LSTM else h
    with pytest.raises(RuntimeError, match="batch"):
        op(x, hx, list(rnn._flat_weights), True, 1, 0.0, False, False, True)
