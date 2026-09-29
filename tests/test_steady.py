"""export_steady: the forward graph specialised to steady state (fixed shapes, no length arithmetic)."""
import pytest
import torch
import torch.fx as fx
import torch.nn.functional as F
from torch.utils._pytree import tree_flatten

from model_zoo import ZOO, by_name
from streamization import streamize
from streamization.runner import SteadyRunner
from streamization.steady import _is_narrow

# a `length_step` model accepts only lengths L0 + k*P, which the repeat-and-remainder input built here is not
_ENTRIES = [e for e in ZOO if e.expect_error is None and "pretrained" not in e.tags and e.length_step is None]


def _streamized(entry):
    m, x = entry.build(), entry.example_input()
    if entry.dtype is not None:
        m, x = m.to(entry.dtype), x.to(entry.dtype)
    return streamize(m, x, entry.time_dim, batch_dim=entry.batch_dim, length_step=entry.length_step), x


def _long_input(x, t, frames):
    """x repeated along time to at least `frames` frames, plus a few so the flush gets a remainder."""
    reps = -(-(frames + 3) // x.shape[t])
    return torch.cat([x] * reps, dim=t)


def _values(gm, args) -> list:
    """Every value the graph computes, for asserting what kind of nodes are left."""
    class Rec(fx.Interpreter):
        seen = []

        def run_node(self, n):
            v = super().run_node(n)
            self.seen.append((n, v))
            return v
    rec = Rec(gm)
    rec.seen = []
    rec.run(*args)
    return rec.seen


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e.name)
def test_steady_graph_matches_the_stream(entry):
    res, x = _streamized(entry)
    t = res.time_dim
    hops = [res.min_hop] if "image" in entry.tags else [res.min_hop, 2 * res.min_hop]
    for hop in hops:
        st = res.export_steady(hop)
        xx = _long_input(x, t, (st.warmup_calls + 4) * hop)
        # steady calls: the same ops on the same values, bit for bit
        ref, run = res.runner(batch_size=st.batch_size), SteadyRunner(res, st)
        for k in range(xx.shape[t] // hop):
            c = xx.narrow(t, k * hop, hop)
            a, b = tree_flatten(ref.feed(c))[0], tree_flatten(run.feed(c))[0]
            assert all(torch.equal(u, v) for u, v in zip(a, b)), (hop, k)
        # the whole run, flush included: a steady state is a strided view where the eager graph had a
        # copy, so the flush's kernel may round differently in the last bit
        a = tree_flatten(res.runner(batch_size=st.batch_size).run(xx, hop=hop))[0]
        b = tree_flatten(SteadyRunner(res, st).run(xx))[0]
        assert len(a) == len(b) and all(torch.allclose(u, v, rtol=1e-12, atol=1e-12) for u, v in zip(a, b))


@pytest.mark.parametrize("entry", _ENTRIES, ids=lambda e: e.name)
def test_static_warmup_graphs_match_the_stream(entry):
    """static_warmup: every call -- warm-up included -- runs a static graph, bit for bit the eager stream."""
    res, x = _streamized(entry)
    t = res.time_dim
    st = res.export_steady(res.min_hop, static_warmup=True)
    assert len(st.warmup) == st.warmup_calls
    xx = _long_input(x, t, (st.warmup_calls + 4) * st.hop)
    ref = res.runner(batch_size=st.batch_size)
    run = SteadyRunner(res, st, warmup_programs=[w.gm for w in st.warmup])
    for k in range(xx.shape[t] // st.hop):
        c = xx.narrow(t, k * st.hop, st.hop)
        a, b = tree_flatten(ref.feed(c))[0], tree_flatten(run.feed(c))[0]
        assert all(torch.equal(u, v) for u, v in zip(a, b)), k
    assert all(torch.equal(u, v) for u, v in zip(ref.states, run.states))


@pytest.mark.parametrize("name", ["conv_causal_tcn", "residual_causal_and_noncausal", "crnn", "convt_big_padding",
                                  "layout_crop_head_and_tail_chain", "multi_rate_fusion"])
def test_steady_graph_is_static(name):
    res, x = _streamized(by_name(name))
    st = res.export_steady()
    args = st.example_inputs()
    seen = _values(st.gm, args)
    left = [n.name for n, v in seen if isinstance(v, (int, bool)) and n.op != "placeholder"]
    assert not left, f"length arithmetic left: {left}"
    for n, v in seen:
        if _is_narrow(n):
            assert tuple(v.shape) != tuple(dict(seen)[n.args[0]].shape), f"identity narrow {n.name}"
        if n.op == "call_function" and n.target is F.pad:
            assert any(p != 0 for p in n.args[1]), f"zero pad {n.name}"
    # shapes depend on nothing but the signature
    other = tuple(torch.randn_like(a) if a.is_floating_point() else a for a in args)
    s1 = [tuple(v.shape) for _, v in seen if isinstance(v, torch.Tensor)]
    s2 = [tuple(v.shape) for _, v in _values(st.gm, other) if isinstance(v, torch.Tensor)]
    assert s1 == s2


@pytest.mark.parametrize("name", ["conv_causal_tcn", "residual_causal_and_noncausal", "crnn", "unet_convt"])
def test_steady_graph_exports(name):
    res, _ = _streamized(by_name(name))
    st = res.export_steady()
    ep = st.export()
    args = st.example_inputs()
    a, b = tree_flatten(ep.module()(*args))[0], tree_flatten(st.gm(*args))[0]
    assert all(torch.equal(u, v) for u, v in zip(a, b))


def test_empty_steady_states_leave_the_signature():
    res, x = _streamized(by_name("conv_causal_tcn"))
    st = res.export_steady()
    assert len(st.state_names) < len(res.state_specs)
    dropped = {s.name for s in res.state_specs} - set(st.state_names)
    assert all(s.steady_frames == 0 for s in res.state_specs if s.name in dropped)


def test_hop_must_be_a_multiple_of_the_minimal_hop():
    res, _ = _streamized(by_name("conv_strided_dilated"))
    assert res.min_hop > 1
    with pytest.raises(ValueError, match="multiple of the minimal hop"):
        res.export_steady(res.min_hop + 1)


def test_steady_runner_rejects_other_chunk_sizes():
    res, x = _streamized(by_name("conv_causal_tcn"))
    st = res.export_steady()
    run = SteadyRunner(res, st)
    t = res.time_dim
    for _ in range(st.warmup_calls):
        run.feed(x.narrow(t, 0, st.hop))
    with pytest.raises(ValueError, match="steady-state chunks"):
        run.feed(x.narrow(t, 0, st.hop + 1))


# --------------------------------------------------------------------------------------
# quantized graphs: the steady graph has the backend's patterns back
# --------------------------------------------------------------------------------------


def quantized_conv_patterns(gm) -> int:
    """convs a PT2E backend would fuse: dequantize(act) & dequantize(weight) -> conv [-> relu] -> quantize.

    Transposed convs are left out: a streamed one adds its output into the overlap tail (a float
    state) before the bias and the quantize, which no single quantized kernel can express.
    """
    n_ok = 0
    for c in gm.graph.nodes:
        if c.op != "call_function" or "conv" not in str(c.target) or "transpose" in str(c.target):
            continue
        out = c
        if len(out.users) == 1 and "relu" in str(next(iter(out.users)).target):
            out = next(iter(out.users))
        if "dequantize" in str(c.args[0].target) and "dequantize" in str(c.args[1].target) and out.users and \
                all("quantize_per_tensor" in str(u.target) for u in out.users):
            n_ok += 1
    return n_ok


def quantized(name, batch=2, subpixel=False):
    pytest.importorskip("torchao")
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    from pt2e_quantizer import StaticInt8Quantizer
    from streamization import export_for_streaming

    entry = by_name(name)
    x = torch.randn(batch, *entry.example_input().shape[1:])
    p = prepare_pt2e(export_for_streaming(entry.build(), x, entry.time_dim, entry.batch_dim,
                                          subpixel_convtranspose=subpixel),
                     StaticInt8Quantizer(backend_like=True))
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        p(torch.randn(x.shape, generator=g))
    return entry, convert_pt2e(p), x


@pytest.mark.parametrize("name", ["residual_causal_and_noncausal", "conv_pool_downsample", "tasnet_like_separator",
                                  "wavenet_gated"])
def test_steady_graph_restores_the_quantized_patterns(name):
    entry, q, x = quantized(name)
    offline = quantized_conv_patterns(torch.export.export(q, (x,)).module())
    res = streamize(q, x, entry.time_dim, batch_dim=entry.batch_dim)
    st = res.export_steady(4 * res.min_hop)
    steady = st.export().module()
    assert offline > 0
    # every conv of the offline graph is fusable again -- and by default streamize also rewrote the
    # quantized transposed convs to sub-pixel form, which the offline count leaves out, so all are
    convs = [n for n in steady.graph.nodes if n.op == "call_function" and "conv" in str(n.target)]
    assert quantized_conv_patterns(steady) == len(convs) >= offline
    # the unspecialised forward graph, exported at the same steady inputs, hides every one of them
    from streamization.steady import warm_up
    W, snapshots, shape = warm_up(res, st.hop, st.batch_size)
    raw = torch.export.export(res.forward_gm, (torch.zeros(shape), *snapshots[W])).module()
    assert quantized_conv_patterns(raw) == 0
