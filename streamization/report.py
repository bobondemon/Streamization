"""Analysis report (per-node table, keeping / working buffer)."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Optional

import math

import torch
import torch.fx as fx
from torch.utils._pytree import tree_flatten

from .analysis import Analysis
from .temporal import NEG_INF, Kind


_MAX_WARMUP_CALLS = 64                 # streamize() measures every model, so this bounds what that costs


class _LiveTracker(fx.Interpreter):
    """Run one call and record, per node, the storages its output owns."""

    def __init__(self, gm):
        super().__init__(gm)
        self.records = []          # (node, {(ptr, nbytes)})

    def run_node(self, n):
        out = super().run_node(n)
        leaves, _ = tree_flatten(out)
        st = set()
        for l in leaves:
            if isinstance(l, torch.Tensor) and l.numel() > 0:
                s = l.untyped_storage()
                st.add((s.data_ptr(), s.nbytes()))
        self.records.append((n, st))
        return out


def measure_working_buffer(result, n_warmup: int = None):
    """Peak bytes of simultaneously live tensor storage during one steady-state forward call.

    The stream is warmed by feeding it, unless that takes more than `_MAX_WARMUP_CALLS` calls: then it starts
    from states of the analysed steady size, as only the sizes matter here.

    Returns (peak_bytes, peak_node_name, per_original_node_max_bytes).
    """
    an = result.analysis.analysis if hasattr(result.analysis, "analysis") else result.analysis
    hop = result.hop
    shape = list(result.input_shape)
    shape[result.time_dim] = hop
    dt = result.input_dtype
    # an integer input (token ids) is measured on zeros: a valid id for any embedding table
    x = torch.randn(shape, dtype=dt) if dt.is_floating_point or dt.is_complex else torch.zeros(shape, dtype=dt)
    runner = result.runner()
    if n_warmup is None:
        n_warmup = math.ceil((an.T_warm + 1) / hop) + 2
        if n_warmup > _MAX_WARMUP_CALLS:
            runner.states = _steady_sized_states(result)
            n_warmup = 1                  # one call, so that each state is again a view into that call's buffer
    with torch.no_grad():
        for _ in range(n_warmup):
            runner.feed(x)
        tracker = _LiveTracker(result.forward_gm)
        tracker.run(x, *runner.states)
    nodes = [n for n, _ in tracker.records]
    index = {n: i for i, n in enumerate(nodes)}
    last_use = {}
    for n in nodes:
        last_use[n] = max([index[u] for u in n.users if u in index] + [index[n]])
    store = dict(tracker.records)
    peak, peak_node, per_orig = 0, None, {}
    for i, n in enumerate(nodes):
        live = set()
        for m in nodes[: i + 1]:
            if last_use[m] >= i or m.op == "output":
                live |= store[m]
        total = sum(nb for _, nb in live)
        if total > peak:
            peak, peak_node = total, n.name
        if n.op == "placeholder":
            continue
        orig = n.meta.get("orig", n.name)
        per_orig[orig] = max(per_orig.get(orig, 0), total)
    return peak, peak_node, per_orig


def _steady_sized_states(result) -> list:
    """States as long as a warm stream's. They hold ones: a delayed frame count may be divided by, and a frame
    index or a token id must stay inside its table."""
    return [t if st.time_dim is None else torch.ones(st.concrete_shape(st.steady_frames, result.example_batch), dtype=t.dtype)
            for st, t in zip(result.state_specs, result.init_state())]


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, Fraction):
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    if isinstance(v, float):
        if v == float("inf"):
            return "inf"
        if v == NEG_INF:
            return "-inf"
        return f"{v:g}"
    return str(v)


@dataclass
class Report:
    analysis: Analysis
    working_bytes: Optional[int] = None
    working_peak_node: Optional[str] = None

    @classmethod
    def from_analysis(cls, an: Analysis, result=None) -> "Report":
        rep = cls(an)
        if result is not None:
            result.analysis = rep
            peak, node, per_orig = measure_working_buffer(result)
            rep.working_bytes, rep.working_peak_node = peak, node
            for name, b in per_orig.items():
                if name in an.infos:
                    an.infos[name].live_bytes_here = b
        return rep

    # ---- scalars -------------------------------------------------------------------------
    @property
    def min_hop(self) -> int:
        return self.analysis.min_hop

    @property
    def hop(self) -> int:
        return self.analysis.hop

    @property
    def receptive_field(self):
        return self.analysis.receptive_field

    @property
    def effective_stride(self):
        """Net-input frames per output frame (`S`); the 'effective stride' of the RF literature."""
        return self.analysis.S_out

    @property
    def effective_padding(self):
        """`-a` of the output: output frame `j` starts at input frame `j*S - effective_padding`."""
        infos = self.analysis.output_infos
        if not infos or infos[0].a is None or infos[0].a == NEG_INF:
            return None
        return -infos[0].a

    @property
    def lookahead(self):
        return self.analysis.lookahead

    @property
    def keeping_bytes(self) -> int:
        return self.analysis.keeping_bytes_steady

    @property
    def keeping_bytes_max(self) -> int:
        return self.analysis.keeping_bytes_max

    # ---- tables --------------------------------------------------------------------------
    def rows(self) -> list:
        an = self.analysis
        rows = []
        for name in an.order:
            i = an.infos[name]
            if i.spec is None or i.S is None:
                continue
            s = i.spec
            rows.append({
                "node": name, "kind": s.kind.value, "k": s.k_eff if s.kind in (Kind.WINDOW, Kind.CONVT) else None,
                "s": s.s if s.kind in (Kind.WINDOW, Kind.CONVT) else None,
                "pl": s.pl if s.kind is Kind.WINDOW else (s.p if s.kind is Kind.CONVT else None),
                "pr": s.pr if s.kind is Kind.WINDOW else None,
                "S": i.S, "rate": i.rate, "a": i.a, "b": i.b, "rf": i.rf, "lookahead": i.lookahead,
                "in/call": i.in_frames_per_call, "out/call": i.out_frames_per_call,
                "state_frames": sum(st.steady_frames for st in i.states if st.time_dim is not None) or (len(i.states) and "fixed") or 0,
                "keeping_bytes": sum(st.bytes_steady for st in i.states),
                "live_bytes": i.live_bytes_here or None,
            })
        return rows

    def to_dict(self) -> dict:
        an = self.analysis
        return {
            "min_hop": an.min_hop, "hop": an.hop, "receptive_field": an.receptive_field, "lookahead": an.lookahead,
            "S_out": _fmt(an.S_out), "keeping_bytes_steady": an.keeping_bytes_steady, "keeping_bytes_max": an.keeping_bytes_max,
            "working_bytes": self.working_bytes, "working_peak_node": self.working_peak_node,
            "states": [{"name": s.name, "owner": s.owner, "role": s.role, "shape": s.shape, "dtype": str(s.dtype),
                        "init_frames": s.init_frames, "steady_frames": s.steady_frames, "max_frames": s.max_frames,
                        "bytes_steady": s.bytes_steady, "bytes_max": s.bytes_max} for s in an.state_specs],
            "nodes": [{k: (_fmt(v) if isinstance(v, (Fraction, float)) else v) for k, v in r.items()} for r in self.rows()],
            "sync": [{"node": d["node"], "S": _fmt(d["S"]), "misaligned": d["misaligned"], "centre_spread": _fmt(d["centre_spread"]),
                      "branches": [{k: (_fmt(v) if isinstance(v, (Fraction, float)) else v) for k, v in b.items()} for b in d["branches"]]}
                     for d in an.sync_details()],
        }

    def to_table(self) -> str:
        cols = ["node", "kind", "k", "s", "pl", "pr", "S", "rate", "a", "b", "rf", "lookahead", "in/call", "out/call",
                "state_frames", "keeping_bytes", "live_bytes"]
        rows = self.rows()
        cells = [[_fmt(r[c]) for c in cols] for r in rows]
        widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(cols)]
        lines = [" ".join(c.ljust(w) for c, w in zip(cols, widths)), " ".join("-" * w for w in widths)]
        lines += [" ".join(c.ljust(w) for c, w in zip(row, widths)) for row in cells]
        an = self.analysis
        lines.append("")
        lines.append(f"min hop = {an.min_hop} frames, hop = {an.hop}; S_out = {_fmt(an.S_out)}; "
                     f"receptive field = {_fmt(an.receptive_field)} input frames; lookahead = {_fmt(an.lookahead)} input frames")
        lines.append(f"keeping buffer = {an.keeping_bytes_steady} bytes (steady), {an.keeping_bytes_max} bytes (max during warm-up)")
        if self.working_bytes is not None:
            lines.append(f"working buffer = {self.working_bytes} bytes (peak at node '{self.working_peak_node}')")
        sync = an.sync_details()
        if sync:
            lines.append("")
            lines.append("branch alignment (multi-input nodes; offsets in net-input frames, delay in frames of that branch):")
            for d in sync:
                parts = [f"{b['input']} [{_fmt(b['a'])}, {_fmt(b['b'])}] centre={_fmt(b['centre'])} delay={b['delay_steady']}"
                         + (f" (max {b['delay_max']})" if b["delay_max"] != b["delay_steady"] else "") for b in d["branches"]]
                flag = f"  -> MISALIGNED centres (spread {_fmt(d['centre_spread'])}; re-aligned by delay lines)" if d["misaligned"] else "  -> aligned"
                lines.append(f"  {d['node']}: " + " | ".join(parts) + flag)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_table()
