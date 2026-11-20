"""Opaque RNN ops for torch.export: keep the time axis of an exported nn.GRU / LSTM / RNN dynamic.

torch.export (torch 2.13, strict or not) traces `aten.gru.input` & co. through their
CompositeImplicitAutograd decomposition, which unrolls the recurrence one frame at a time and
so specialises the sequence length to the example's. Every size derived from it downstream --
a `reshape(B * T, ...)` after the RNN, the input placeholder itself -- is then a constant, and
the graph no longer runs at any other length: neither the second shape probe of `streamize`
nor the stream can use it.

`opaque_rnns(model)` swaps, for the duration of an export, the forward of every nn.RNNBase in
`model` for one that calls `streamization::gru` (lstm / rnn_tanh / rnn_relu): custom ops with
exactly the ATen schema, whose kernel *is* the ATen op, whose fake kernel only computes the
output shapes (the length stays symbolic), and whose backward recomputes the ATen op under
autograd (so a `prepare_qat_pt2e` graph still trains). The registry handles them as it handles
the ATen ops (`registry/handlers/recurrent.py`).

`rnn_ops_to_aten(gm)` puts the ATen ops back, for a graph whose shapes are fixed anyway -- the
steady-state graph handed to a backend (`steady.SteadyGraph.export`).
"""
from __future__ import annotations

import contextlib
from typing import List, Tuple

import torch
import torch.fx as fx
import torch.nn as nn
from torch import Tensor

aten = torch.ops.aten


def _out_shapes(input: Tensor, hs: list, bidirectional: bool) -> tuple:
    d = 2 if bidirectional else 1
    return (input.new_empty((*input.shape[:-1], d * hs[0].shape[-1])), *[h.new_empty(h.shape) for h in hs])


def _recompute_backward(aten_op, lstm: bool):
    """d(outputs)/d(input, hx, params) by re-running the ATen op under autograd."""
    def backward(ctx, *grads):
        input, *rest = ctx.saved_tensors
        n_h = 2 if lstm else 1
        hs, params = list(rest[:n_h]), list(rest[n_h:])
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_(t.is_floating_point()) for t in (input, *hs, *params)]
            li, lh, lp = leaves[0], leaves[1:1 + n_h], leaves[1 + n_h:]
            outs = aten_op(li, lh if lstm else lh[0], lp, *ctx.flags)
            pairs = [(o, g) for o, g in zip(outs, grads) if g is not None]
            got = torch.autograd.grad([o for o, _ in pairs], leaves, [g for _, g in pairs], allow_unused=True)
        gi, gh, gp = got[0], list(got[1:1 + n_h]), list(got[1 + n_h:])
        return (gi, gh if lstm else gh[0], gp) + (None,) * 6

    def setup_context(ctx, inputs, output):
        input, hx, params, *flags = inputs
        hs = list(hx) if lstm else [hx]
        ctx.save_for_backward(input, *hs, *params)
        ctx.flags = tuple(flags)
    return backward, setup_context


def _check_hx_batch(input: Tensor, hs: list, batch_first: bool) -> None:
    """Raise where ATen raises on macOS but aborts the whole process on Linux (oneDNN).

    A graph exported at batch 1 bakes the initial state's batch in; `streamize` then probes with batch + 1
    to find the batch axis and relies on getting a RuntimeError back to disable it, so the mismatch must
    be an error here, not a crash inside the kernel.
    """
    if input.dim() != 3:                # unbatched (T, C): hx is (layers, H), nothing to compare
        return
    batch = input.shape[0 if batch_first else 1]
    for h in hs:
        if h.dim() == 3 and h.shape[1] != batch:
            raise RuntimeError(f"RNN initial state has batch {h.shape[1]} but the input has batch {batch}")


@torch.library.custom_op("streamization::gru", mutates_args=())
def gru(input: Tensor, hx: Tensor, params: List[Tensor], has_biases: bool, num_layers: int, dropout: float,
        train: bool, bidirectional: bool, batch_first: bool) -> Tuple[Tensor, Tensor]:
    _check_hx_batch(input, [hx], batch_first)
    out, h = aten.gru.input(input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
    return out, h


@torch.library.custom_op("streamization::lstm", mutates_args=())
def lstm(input: Tensor, hx: List[Tensor], params: List[Tensor], has_biases: bool, num_layers: int, dropout: float,
         train: bool, bidirectional: bool, batch_first: bool) -> Tuple[Tensor, Tensor, Tensor]:
    _check_hx_batch(input, hx, batch_first)
    out, h, c = aten.lstm.input(input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
    return out, h, c


@torch.library.custom_op("streamization::rnn_tanh", mutates_args=())
def rnn_tanh(input: Tensor, hx: Tensor, params: List[Tensor], has_biases: bool, num_layers: int, dropout: float,
             train: bool, bidirectional: bool, batch_first: bool) -> Tuple[Tensor, Tensor]:
    _check_hx_batch(input, [hx], batch_first)
    out, h = aten.rnn_tanh.input(input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
    return out, h


@torch.library.custom_op("streamization::rnn_relu", mutates_args=())
def rnn_relu(input: Tensor, hx: Tensor, params: List[Tensor], has_biases: bool, num_layers: int, dropout: float,
             train: bool, bidirectional: bool, batch_first: bool) -> Tuple[Tensor, Tensor]:
    _check_hx_batch(input, [hx], batch_first)
    out, h = aten.rnn_relu.input(input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first)
    return out, h


for _op in (gru, rnn_tanh, rnn_relu):
    _op.register_fake(lambda input, hx, params, *flags: _out_shapes(input, [hx], flags[4]))
lstm.register_fake(lambda input, hx, params, *flags: _out_shapes(input, list(hx), flags[4]))

_TO_ATEN = {torch.ops.streamization.gru.default: aten.gru.input,
            torch.ops.streamization.lstm.default: aten.lstm.input,
            torch.ops.streamization.rnn_tanh.default: aten.rnn_tanh.input,
            torch.ops.streamization.rnn_relu.default: aten.rnn_relu.input}
OPAQUE_RNN_OPS = frozenset(_TO_ATEN)
LSTM_OPS = frozenset({torch.ops.streamization.lstm.default})

for _op, (_aten_op, _is_lstm) in ((gru, (aten.gru.input, False)), (lstm, (aten.lstm.input, True)),
                                   (rnn_tanh, (aten.rnn_tanh.input, False)), (rnn_relu, (aten.rnn_relu.input, False))):
    _bw, _setup = _recompute_backward(_aten_op, _is_lstm)
    _op.register_autograd(_bw, setup_context=_setup)


def _opaque_forward(self: nn.RNNBase, input: Tensor, hx=None):
    """nn.RNNBase.forward (no PackedSequence) through the streamization:: ops."""
    batched = input.dim() == 3
    if not batched:
        input = input.unsqueeze(1 if not self.batch_first else 0)
        if hx is not None:
            hx = tuple(h.unsqueeze(1) for h in hx) if isinstance(hx, tuple) else hx.unsqueeze(1)
    d = 2 if self.bidirectional else 1
    batch = input.size(0 if self.batch_first else 1)
    lstm = isinstance(self, nn.LSTM)
    if hx is None:
        real_h = self.proj_size if lstm and self.proj_size > 0 else self.hidden_size
        kw = {"dtype": input.dtype, "device": input.device}      # aten.zeros: what export writes for an omitted hx
        h0 = torch.zeros(self.num_layers * d, batch, real_h, **kw)
        hx = (h0, torch.zeros(self.num_layers * d, batch, self.hidden_size, **kw)) if lstm else h0
    flags = (self.bias, self.num_layers, float(self.dropout), self.training, self.bidirectional, self.batch_first)
    # the parameters by name: export would lift the cached self._flat_weights list as constant copies,
    # which a QAT graph then never updates
    weights = [getattr(self, name) for name in self._flat_weights_names]
    if lstm:
        out, h, c = torch.ops.streamization.lstm(input, list(hx), weights, *flags)
        state = (h, c)
    else:
        op = {"GRU": torch.ops.streamization.gru, "RNN_TANH": torch.ops.streamization.rnn_tanh,
              "RNN_RELU": torch.ops.streamization.rnn_relu}[self.mode]
        out, state = op(input, hx, weights, *flags)
    if not batched:
        out = out.squeeze(1 if not self.batch_first else 0)
        state = tuple(s.squeeze(1) for s in state) if lstm else state.squeeze(1)
    return out, state


@contextlib.contextmanager
def opaque_rnns(model: nn.Module):
    """Within the block, every nn.GRU / LSTM / RNN of `model` calls the streamization:: ops (see the module doc)."""
    swapped = []
    for m in model.modules():
        if isinstance(m, nn.RNNBase) and "forward" not in m.__dict__:
            m.forward = _opaque_forward.__get__(m)
            swapped.append(m)
    try:
        yield model
    finally:
        for m in swapped:
            del m.forward


def rnn_ops_to_aten(gm: fx.GraphModule) -> fx.GraphModule:
    """Replace the streamization:: RNN ops of `gm` by their ATen ops, in place (same schema, same values)."""
    changed = False
    for n in gm.graph.nodes:
        if n.op == "call_function" and n.target in _TO_ATEN:
            n.target = _TO_ATEN[n.target]
            changed = True
    if changed:
        gm.recompile()
    return gm
