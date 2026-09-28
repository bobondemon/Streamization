"""Convenience wrappers to drive a streamized model chunk by chunk."""
from __future__ import annotations

from typing import Optional

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from .temporal import StreamizeResult


def _empty_chunk(result: StreamizeResult, like: Optional[torch.Tensor], batch_size=None, device=None, dtype=None):
    if like is not None:
        return like.narrow(result.time_dim, 0, 0)
    shape = list(result.input_shape)
    shape[result.time_dim] = 0
    if batch_size is not None and result.batch_dim is not None:
        shape[result.batch_dim] = batch_size
    return torch.zeros(shape, device=device, dtype=dtype or result.input_dtype)


class StreamRunner:
    """Feed chunks to a streamized model while carrying its state."""

    def __init__(self, result: StreamizeResult, batch_size: Optional[int] = None, device=None, dtype=None):
        self.result = result
        self.batch_size, self.device, self.dtype = batch_size, device, dtype
        self.reset()

    def reset(self) -> None:
        self.states = self.result.init_state(self.batch_size, self.device, self.dtype)
        self._last = None

    def feed(self, chunk: torch.Tensor):
        out = self.result.forward_gm(chunk, *self.states)
        self.states = list(out[1:])
        self._last = chunk
        return out[0]

    def flush(self, last: Optional[torch.Tensor] = None):
        if last is None:
            last = _empty_chunk(self.result, self._last, self.batch_size, self.device, self.dtype)
        out = self.result.flush_gm(last, *self.states)
        self.reset()
        return out[0]

    def run(self, x: torch.Tensor, hop: Optional[int] = None, chunk_sizes=None):
        """Stream a whole sequence (chunks of `hop`, or the explicit `chunk_sizes`) and concatenate the outputs."""
        t = self.result.time_dim
        L = x.shape[t]
        outs = []
        if chunk_sizes is None:
            hop = hop or self.result.hop
            chunk_sizes = [hop] * (L // hop) + ([L % hop] if L % hop else [])
        pos = 0
        for c in chunk_sizes:
            outs.append(self.feed(x.narrow(t, pos, c)))
            pos += c
        assert pos == L, "chunk_sizes must sum to the sequence length"
        outs.append(self.flush())
        return concat_outputs(self.result, outs)


class SteadyRunner(StreamRunner):
    """StreamRunner that switches to a steady-state graph once the stream is warm.

    The first `steady.warmup_calls` calls run `result.forward_gm`; after that each call runs
    `program` -- `steady.gm` by default, or any callable with its signature, e.g. a lowered
    backend method -- on the states `steady.state_names`, keeping the ones it dropped (empty
    in steady state) unchanged. From then on a chunk must be exactly `steady.hop` frames.
    `flush` is the ordinary flush graph.

    `warmup_programs` (one per warm-up call, from `export_steady(..., static_warmup=True)`: the
    `steady.warmup[k].gm`, or their lowered methods) runs the warm-up calls too, so that every call
    of the stream is the backend's; then chunks must be `steady.hop` frames from the first call.
    """

    def __init__(self, result: StreamizeResult, steady, program=None, device=None, dtype=None, warmup_programs=None):
        self.steady = steady
        self.program = steady.gm if program is None else program
        names = [s.name for s in result.state_specs]
        self._kept = [names.index(n) for n in steady.state_names]
        self.warmup_programs = None
        if warmup_programs is not None:
            if len(warmup_programs) != steady.warmup_calls or len(steady.warmup) != steady.warmup_calls:
                raise ValueError(f"need one warm-up program per warm-up call ({steady.warmup_calls}); build the "
                                 "steady graph with export_steady(..., static_warmup=True)")
            self.warmup_programs = list(warmup_programs)
            self._warm_in = [[names.index(n) for n in w.state_names] for w in steady.warmup]
            self._warm_out = [[names.index(n) for n in w.output_names] for w in steady.warmup]
        super().__init__(result, batch_size=steady.batch_size, device=device, dtype=dtype)

    def reset(self) -> None:
        super().reset()
        self.calls = 0

    def feed(self, chunk: torch.Tensor):
        if self.calls < self.steady.warmup_calls and self.warmup_programs is None:
            self.calls += 1
            return super().feed(chunk)
        if tuple(chunk.shape) != tuple(self.steady.input_shape):
            raise ValueError(f"steady-state chunks must have shape {tuple(self.steady.input_shape)}, got "
                             f"{tuple(chunk.shape)}; use StreamRunner for arbitrary chunking")
        if self.calls < self.steady.warmup_calls:             # a static warm-up graph
            k = self.calls
            program, ins, outs = self.warmup_programs[k], self._warm_in[k], self._warm_out[k]
            dense = program is not self.steady.warmup[k].gm
        else:
            program, ins, outs = self.program, self._kept, self._kept
            dense = program is not self.steady.gm
        args = (chunk, *(self.states[i] for i in ins))
        if dense:                                             # a lowered program (ExecuTorch) wants dense inputs
            args = tuple(a.contiguous() for a in args)
        out = program(*args)
        for i, new in zip(outs, out[1:]):
            self.states[i] = new
        self.calls += 1
        self._last = chunk
        return out[0]

    def run(self, x: torch.Tensor, hop: Optional[int] = None, chunk_sizes=None):
        """Stream `x` in chunks of `steady.hop` frames; a shorter remainder goes to the flush."""
        if chunk_sizes is not None or (hop is not None and hop != self.steady.hop):
            raise ValueError("SteadyRunner streams in chunks of exactly steady.hop frames")
        t = self.result.time_dim
        hop = self.steady.hop
        n, rest = divmod(x.shape[t], hop)
        outs = [self.feed(x.narrow(t, k * hop, hop)) for k in range(n)]
        outs.append(self.flush(x.narrow(t, n * hop, rest)))
        return concat_outputs(self.result, outs)


def concat_outputs(result: StreamizeResult, outs: list):
    """Concatenate per-chunk outputs along their time dims (non-time outputs: take the last)."""
    specs = result.output_time_dims
    flat_specs, tree = tree_flatten(specs)
    flats = [tree_flatten(o)[0] for o in outs]
    merged = []
    for i, td in enumerate(flat_specs):
        items = [f[i] for f in flats]
        if td is None:
            merged.append(items[-1])
        else:
            merged.append(torch.cat(items, td))
    return tree_unflatten(merged, tree)


def verify_equivalence(gm, result: StreamizeResult, x: torch.Tensor, hops=(None,), rtol=1e-5, atol=1e-6, chunk_sizes=None,
                       min_scale=None):
    """Max abs error between offline gm(x) and the streamed result; raises AssertionError if not allclose.

    allclose accepts |a - b| <= atol + rtol * |b|, so an offline output far below `atol` passes
    against anything -- all zeros, or the right values shifted by a frame. Every floating output
    must therefore reach `min_scale` (default 100 * atol), or the check refuses to vouch for it.
    """
    min_scale = 100 * atol if min_scale is None else min_scale
    with torch.no_grad():
        ref = gm(x)
        for i, a in enumerate(tree_flatten(ref)[0]):
            if torch.is_tensor(a) and a.is_floating_point() and a.numel():
                scale = a.abs().max().item()
                assert scale >= min_scale, (
                    f"offline output {i} peaks at {scale:.2g}, below min_scale={min_scale:.2g}: allclose "
                    f"with atol={atol:.2g} could not tell it from zeros; rescale the model or its input")
        worst = 0.0
        cases = [("chunks", chunk_sizes)] if chunk_sizes is not None else [(h, None) for h in hops]
        for h, cs in cases:
            out = StreamRunner(result).run(x, hop=h, chunk_sizes=cs)
            rf, _ = tree_flatten(ref)
            of, _ = tree_flatten(out)
            assert len(rf) == len(of)
            for a, b in zip(rf, of):
                assert a.shape == b.shape, f"shape mismatch at hop={h}: offline {tuple(a.shape)} vs stream {tuple(b.shape)}"
                err = (a - b).abs().max().item() if a.numel() else 0.0
                worst = max(worst, err)
                assert torch.allclose(a, b, rtol=rtol, atol=atol), f"mismatch at hop={h}: max abs err {err}"
    return worst
