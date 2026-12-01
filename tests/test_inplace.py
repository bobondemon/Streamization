"""In-place writes stream exactly or are refused with the write's node named (`streamization.inplace`).

The reference is always the untouched nn.Module, run eagerly on its own copy of the input: the traced graph is
what used to lose the write, so it cannot be its own oracle (`verify_equivalence` would compare wrong with wrong).
"""
from __future__ import annotations

import copy
import operator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import fx

from streamization import UnsupportedOpError, export_for_streaming, streamize
from streamization.registry import register_handler, register_pointwise, scoped, single_time_input, window_spec
from streamization.rewrite import subpixel_convtranspose
from streamization.runner import SteadyRunner

C, T = 4, 23
STALE = "reads afterwards through another tensor"
STATE = "writes in place into module state"


class Net(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.up = nn.ConvTranspose1d(C, C, 4, 2, 1)
        self.act = nn.LeakyReLU(0.3, inplace=True)
        self.gain = nn.Parameter(torch.full((1, C, 1), 1.5))

    def forward(self, x):
        return self.f(self, x)


def _net(f):
    torch.manual_seed(0)
    return Net(f).double().eval()


def _input(channels=C, length=T):
    return torch.randn(2, channels, length, dtype=torch.float64)


def _as_given(model, how):
    return {"module": lambda: model, "symbolic_trace": lambda: fx.symbolic_trace(model)}[how]()


def assert_streams_like_untouched(f, how="symbolic_trace", x=None, **options):
    model = _net(f)
    x = _input() if x is None else x
    with torch.no_grad():
        want = copy.deepcopy(model)(x.clone())
    given, before = copy.deepcopy(model), x.clone()
    res = streamize(_as_given(given, how), x, **options)
    for kw in (dict(hop=1), dict(hop=res.min_hop + 2), dict(hop=x.shape[-1]),
               dict(chunk_sizes=[0, 2, 0, 1, x.shape[-1] - 3, 0])):
        with torch.no_grad():
            got = res.runner().run(x, **kw)
        assert got.shape == want.shape and torch.allclose(got, want, rtol=1e-9, atol=1e-10), kw
    assert torch.equal(x, before), "wrote into the caller's tensor"
    for (name, a), b in zip(model.state_dict().items(), given.state_dict().values()):
        assert torch.equal(a, b), f"wrote into the caller's {name}"
    return res


def assert_refused(f, node, reason, how="symbolic_trace", x=None, **options):
    graph = _as_given(_net(f), how)
    with pytest.raises(UnsupportedOpError, match=reason) as err:
        streamize(graph, _input() if x is None else x, **options)
    assert err.value.node == node


# --- the written tensor is read again: re-pointed, so it streams --------------------------------------------------------


def method_statement(m, x):
    a = x * 2
    a.add_(1)
    return x + a


def method_after_cumsum(m, x):                    # the accumulator state shares the output's memory
    a = torch.cumsum(x, 2)
    a.add_(1)
    return x + a


def several_writes(m, x):
    a = x * 2
    a.add_(1)
    a.mul_(3)
    a.clamp_(min=-4, max=4)
    return a + x


def written_and_returned_both_read(m, x):
    a = x * 2
    b = a.mul_(3)
    return a + 5 * b


def both_returned(m, x):
    a = x * 2
    b = a.sub_(1)
    return torch.cat([a, b], 1)


def read_by_a_fifo_before_the_write(m, x):
    a = x * 2
    c = m.conv(a)
    a.mul_(5)
    return c + a


def read_by_a_fifo_after_the_write(m, x):
    a = x * 2
    a.neg_()
    return m.conv(a) + a


def operand_is_itself(m, x):
    a = x * 2
    a.add_(a, alpha=3)
    return a + x


def operand_is_ahead(m, x):                       # SYNC: the write runs on a delayed chunk
    a = torch.cumsum(x, 2)
    a.add_(m.conv(x))
    return a


def written_is_behind(m, x):
    a = torch.cumsum(m.conv(x), 2)
    a.add_(x)
    return a


def into_the_input(m, x):
    x.add_(1)
    return m.conv(x)


def through_a_same_object_alias(m, x):
    a = x * 2
    a.contiguous().add_(1)
    return a + x


def through_a_tuple_element(m, x):
    best = torch.max(x.unsqueeze(1), 1)
    v = best[0]
    v.add_(1)
    return best[0] + x


def function_relu(m, x):
    a = x * 2
    torch.relu_(a)
    return a + x


def function_after_cumsum(m, x):
    return torch.relu_(torch.cumsum(x, 2)) + 1


def functional_inplace_flag(m, x):
    a = torch.cumsum(x, 2)
    F.relu(a, inplace=True)
    return a + x


def out_argument(m, x):
    a = x * 2
    torch.add(x, 1, out=a)
    return a + x


def module_statement(m, x):
    a = x * 2
    m.act(a)
    return a + x


def module_on_the_input(m, x):
    m.act(x)
    return x * 2


def fill(m, x):                                   # no out-of-place method called `fill`
    a = x * 2
    a.fill_(3)
    return a + x


def zero(m, x):
    return (x * 2).zero_() + x


def keeps_its_dtype(m, x):                        # out of place, int32 + int64 would be int64
    a = (x * 1e9).int()
    a = a.add_((x * 1e9).long() * 7)
    return a.double() + x


def keeps_its_float_dtype(m, x):
    a = x.float()
    a = a.add_(x / 3)
    return a.double() + x


def transposed_conv(m, x):
    a = x * 2
    a.add_(1)
    return m.up(a)


def disjoint_views(m, x):
    a = x * 2
    left, right = a[:, :2], a[:, 2:]
    left = left.relu_()
    return torch.cat([left, right], 1)


def interleaved_views(m, x):
    a = x * 2
    even, odd = a[:, 0::2], a[:, 1::2]
    even.add_(1)
    return torch.cat([even, odd], 1)


def view_whose_base_is_not_read_again(m, x):
    v = (x * 2)[:, :3]
    v.add_(1)
    return v


def only_the_shape_of_the_base_is_read(m, x):
    a = x * 2
    v = a.transpose(1, 2)
    v.add_(1)
    return v.transpose(1, 2).reshape(a.size(0), C, -1)


STREAMS = [method_statement, method_after_cumsum, several_writes, written_and_returned_both_read, both_returned,
           read_by_a_fifo_before_the_write, read_by_a_fifo_after_the_write, operand_is_itself, operand_is_ahead,
           written_is_behind, into_the_input, through_a_same_object_alias, through_a_tuple_element, function_relu,
           function_after_cumsum, functional_inplace_flag, out_argument, module_statement, module_on_the_input, fill,
           zero, keeps_its_dtype, keeps_its_float_dtype, transposed_conv, disjoint_views, interleaved_views,
           view_whose_base_is_not_read_again, only_the_shape_of_the_base_is_read]


@pytest.mark.parametrize("how", ["symbolic_trace", "module"])
@pytest.mark.parametrize("f", STREAMS, ids=lambda f: f.__name__)
def test_streams_like_the_untouched_model(f, how):
    assert_streams_like_untouched(f, how)


@pytest.mark.parametrize("f", [method_after_cumsum, read_by_a_fifo_before_the_write, operand_is_ahead, written_is_behind,
                               functional_inplace_flag, module_statement, fill], ids=lambda f: f.__name__)
def test_the_steady_graph_and_its_export_keep_the_write(f):
    res = assert_streams_like_untouched(f)
    hop = 4 * res.min_hop
    x = _input(length=6 * hop)
    eager = res.runner().run(x, hop=hop)
    steady = res.export_steady(hop)
    assert torch.equal(SteadyRunner(res, steady).run(x, hop=hop), eager)
    assert torch.allclose(SteadyRunner(res, steady, program=steady.export().module()).run(x, hop=hop), eager)


# --- the write is reached through another tensor, or lands in module state: refused -------------------------------------


def write_through_a_view(m, x):
    a = x * 2
    a[:, :2].add_(1)
    return a + x


def write_through_a_transpose(m, x):
    a = x * 2
    a.transpose(1, 2).add_(1)
    return a + x


def write_through_detach(m, x):
    a = x * 2
    a.detach().add_(1)
    return a + x


def base_written_view_read(m, x):
    a = x * 2
    v = a[:, :2]
    a.add_(1)
    return v


def base_written_view_is_a_fifo_input(m, x):
    a = x * 2
    v = a.transpose(1, 2).transpose(1, 2)
    a.add_(1)
    return m.conv(v)


def stale_source_of_an_unused_write(m, x):        # the only reader of the stale value is itself a statement
    a = x * 2
    b = x * 3
    a[:, :2].mul_(2)
    b.add_(a)
    return b


def view_of_a_written_tuple_element(m, x):
    v = torch.max(x.unsqueeze(1), 1)[0]
    head = v[:, :2]
    v.add_(1)
    return head


@pytest.mark.parametrize("how", ["symbolic_trace", "module"])
@pytest.mark.parametrize("f,node", [
    (write_through_a_view, "add_"), (write_through_a_transpose, "add_"), (write_through_detach, "add_"),
    (base_written_view_read, "add_"), (base_written_view_is_a_fifo_input, "add_"),
    (stale_source_of_an_unused_write, "mul_"), (view_of_a_written_tuple_element, "add_"),
], ids=lambda v: getattr(v, "__name__", None))
def test_a_write_seen_through_another_tensor_is_refused(f, node, how):
    assert_refused(f, node, STALE, how)


def weight_of_a_module(m, x):
    m.conv.weight.mul_(2)
    return m.conv(x)


def parameter_read_later(m, x):
    m.gain.mul_(2)
    return x * m.gain


def parameter_read_earlier(m, x):
    y = x * m.gain
    m.gain.add_(1)
    return y


@pytest.mark.parametrize("f,node", [(weight_of_a_module, "mul_"), (parameter_read_later, "mul_"),
                                    (parameter_read_earlier, "add_")], ids=lambda v: getattr(v, "__name__", None))
def test_a_write_into_module_state_that_is_read_is_refused_and_not_applied(f, node):
    model = _net(f)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(UnsupportedOpError, match=STATE) as err:
        streamize(fx.symbolic_trace(model), _input())
    assert err.value.node == node
    for name, v in model.state_dict().items():
        assert torch.equal(v, before[name]), name


def test_a_write_into_module_state_that_nothing_reads_streams():
    def f(m, x):
        m.gain.mul_(2)
        return x * 2
    model = _net(f)
    x = _input()
    res = streamize(fx.symbolic_trace(model), x)
    with torch.no_grad():
        assert torch.allclose(res.runner().run(x, hop=4), x * 2)
    assert torch.equal(model.gain, torch.full((1, C, 1), 1.5, dtype=torch.float64))


class _Counter(nn.Module):
    """A buffer is no Proxy: tracing runs a write computed from module state alone instead of recording it."""

    def __init__(self, write):
        super().__init__()
        self.register_buffer("n", torch.zeros(1, dtype=torch.float64))
        self.const = torch.zeros(1, dtype=torch.float64)
        self.write = write

    def forward(self, x):
        self.write(self)
        return x * self.n


def _iadd(m):
    m.n += 1


def _setitem(m):
    m.n[0] = 3.0


_STATE_WRITES = {"iadd": (_iadd, "n"), "view": (lambda m: m.n[:].add_(1), "n"),
                 "data": (lambda m: m.n.data.add_(1), "n"), "setitem": (_setitem, "n"),
                 "constant": (lambda m: m.const.add_(1), "const")}


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("write", _STATE_WRITES)
def test_a_write_that_tracing_would_run_instead_of_record_is_refused_and_undone(write, inference):
    f, state = _STATE_WRITES[write]
    with torch.inference_mode(inference):
        model = nn.Sequential(_Counter(f))
        with pytest.raises(UnsupportedOpError, match=STATE) as err:
            streamize(model, _input())
    assert err.value.node == f"0.{state}"
    assert torch.equal(model[0].n, torch.zeros(1, dtype=torch.float64))
    assert torch.equal(model[0].const, torch.zeros(1, dtype=torch.float64))


def test_a_buffer_write_that_export_records_is_refused_and_not_applied():
    model = _Counter(_iadd)
    with pytest.raises(UnsupportedOpError, match=STATE):
        streamize(export_for_streaming(model, _input()), _input())
    assert torch.equal(model.n, torch.zeros(1, dtype=torch.float64))


def test_crops_that_are_disjoint_only_at_the_example_length_are_refused():
    def f(m, x):
        a = x * 2
        tail, head = a[:, :, 3:], a[:, :, :-3]
        tail.mul_(2)
        return tail + head
    assert_refused(f, "mul_", STALE, x=_input(length=4))     # [3:4] and [0:1] share no frame; at length 8 they do


def test_an_overlap_that_cannot_be_checked_at_another_length_is_refused():
    def f(m, x):
        a = x * 2
        left, right = a[:, :2], a[:, 2:]
        left = left.relu_()
        return torch.cat([left, right], 1).view(2, C, 6)
    assert_refused(f, "relu_", "cannot be checked at another length", x=_input(length=6))


def _setitem_graph(op, target):
    g = fx.Graph()
    x = g.placeholder("x")
    a = g.call_function(operator.mul, (x, 2))
    g.create_node(op, target, (a, (slice(None), 0), 0.0), {}, "store")
    g.output(g.call_function(operator.add, (a, x)))
    return fx.GraphModule(nn.Module(), g)


@pytest.mark.parametrize("op,target", [("call_function", operator.setitem), ("call_method", "__setitem__")])
def test_setitem_is_refused(op, target):
    with pytest.raises(UnsupportedOpError, match=STALE) as err:
        streamize(_setitem_graph(op, target), _input())
    assert err.value.node == "store"


# --- augmented assignment: only a graph this library traced knows it was one --------------------------------------------


def plain_iadd(m, x):
    y = m.conv(x)
    y += x
    return y


def iadd_on_a_shape(m, x):
    b, c, t = x.shape
    b += 0
    return m.conv(x).reshape(b, c, -1)


@pytest.mark.parametrize("how", ["symbolic_trace", "module"])
@pytest.mark.parametrize("f", [plain_iadd, iadd_on_a_shape], ids=lambda f: f.__name__)
def test_an_augmented_assignment_that_nobody_shares_streams(f, how):
    assert_streams_like_untouched(f, how)


def iadd_alias(m, x):
    a = x * 2
    b = a
    a += 1
    return x + b


def iadd_view(m, x):
    a = x * 2
    v = a[:, :2]
    v += 1
    return x + a


def iadd_attribute_view(m, x):
    a = x.unsqueeze(1) * 2
    v = a.mT
    v += 1
    return a.squeeze(1)


@pytest.mark.parametrize("f", [iadd_alias, iadd_view, iadd_attribute_view], ids=lambda f: f.__name__)
def test_an_augmented_assignment_seen_through_another_name_is_refused(f):
    assert_refused(f, "add", STALE, how="module")


def test_export_for_streaming_refuses_the_augmented_assignment_its_trace_loses():
    with pytest.raises(UnsupportedOpError, match=STALE):
        export_for_streaming(_net(iadd_view), _input())


# --- nothing drops the write before it is seen ---------------------------------------------------------------------------


def test_subpixel_rewrite_keeps_an_unused_write():
    model = _net(transposed_conv)
    x = _input()
    with torch.no_grad():
        want = copy.deepcopy(model)(x.clone())
        rewritten = subpixel_convtranspose(copy.deepcopy(model))
        assert torch.allclose(rewritten(x.clone()), want)
        assert torch.allclose(streamize(rewritten, x).runner().run(x, hop=3), want)
    assert_streams_like_untouched(transposed_conv, subpixel_convtranspose=True)


def test_dead_code_elimination_of_a_pytree_graph_keeps_an_unused_write():
    model = _net(method_statement)
    x = _input()
    gm = fx.symbolic_trace(model, concrete_args={"x": fx.PH})       # a pytree codegen: streamize prunes such a graph
    assert torch.allclose(streamize(gm, x).runner().run(x, hop=4), copy.deepcopy(model)(x.clone()))


def test_streamize_under_inference_mode_still_sees_the_write():
    with torch.inference_mode():
        assert_streams_like_untouched(method_statement)


# --- a user's leaf module --------------------------------------------------------------------------------------------------


class _WritesItsInput(nn.Module):
    def forward(self, x):
        x.add_(1)
        return x


class _LeafTracer(fx.Tracer):
    def is_leaf_module(self, m, name):
        return isinstance(m, _WritesItsInput) or super().is_leaf_module(m, name)


def _with_writing_leaf():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = _WritesItsInput()

        def forward(self, x):
            a = torch.cumsum(x, 2)
            self.leaf(a)
            return a + x

    m = M()
    return m, fx.GraphModule(m, _LeafTracer().trace(m))


def test_a_leaf_module_that_writes_into_its_argument_streams():
    with scoped():
        register_pointwise(_WritesItsInput)
        model, gm = _with_writing_leaf()
        x = _input()
        assert torch.allclose(streamize(gm, x).runner().run(x, hop=3), copy.deepcopy(model)(x.clone()))


def test_a_windowed_op_that_writes_into_its_input_is_refused():
    def spec(ctx):
        a, t = single_time_input(ctx)
        return window_spec(ctx, t, 1, 1, 1, 0, 0, 0.0, 0, {"type": "conv_module"})
    with scoped():
        register_handler(_WritesItsInput, spec)
        _, gm = _with_writing_leaf()
        with pytest.raises(UnsupportedOpError, match="writes in place, which a window op cannot") as err:
            streamize(gm, _input())
        assert err.value.node == "leaf"


# --- what one probe at the example's sizes cannot decide, and what must not be refused for it ----------------------------


def test_a_length_step_shorter_than_the_crops_does_not_shorten_the_overlap_check():
    def f(m, x):
        a = x * 2
        head, tail = a[..., 20:], a[..., :-20]
        tail.add_(1)
        return head + tail
    assert_refused(f, "add_", STALE, x=_input(length=30), length_step=1)        # disjoint up to 40 frames


def test_views_that_overlap_only_in_a_larger_batch_are_refused():
    def f(m, x):
        a = x * 2
        u, v = a[:-1], a[1:]
        u.add_(1)
        return u * v
    assert_refused(f, "add_", STALE)                                            # disjoint in a batch of two only


def test_an_alias_that_exists_only_in_a_batch_of_one_is_refused():
    def f(m, x):
        a = (x * 2).transpose(0, 1)                # contiguous, so `contiguous()` is `a` itself, only when B = 1
        a.contiguous().add_(1)
        return a.transpose(0, 1)
    assert_refused(f, "add_", "aliases change with the size of dim 0", x=torch.randn(1, C, T, dtype=torch.float64))


def test_a_model_valid_only_at_some_lengths_can_still_write_next_to_a_view():
    torch.manual_seed(0)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.down, self.up = nn.Conv1d(C, C, 5, 4), nn.ConvTranspose1d(C, C, 5, 4)

        def forward(self, x):
            y = self.up(self.down(x)) + x          # valid at 4k + 1 frames
            a, b = y[:, :2], y[:, 2:]
            return a.relu_() * b.sigmoid_()

    model, x = M().double().eval(), _input(length=33)
    with torch.no_grad(), pytest.warns(UserWarning, match="only runs for some sequence lengths"):
        res = streamize(fx.symbolic_trace(model), x)
        assert torch.allclose(res.runner().run(x, hop=4), model(x.clone()))


class _TiedBuffers(nn.Module):
    def __init__(self, tie):
        super().__init__()
        self.p = nn.Parameter(torch.full((1, C, 1), 1.5, dtype=torch.float64))
        self.register_buffer("a", torch.ones(1, C, 1, dtype=torch.float64) if tie == "buffers" else self.p.detach())
        self.register_buffer("b", self.a[:])
        self.gain = nn.Parameter(torch.full((1, C, 1), 3.0, dtype=torch.float64))
        self.tie = tie

    def forward(self, x):
        self.a.mul_(self.gain)
        return x * (self.b if self.tie == "buffers" else self.p)


@pytest.mark.parametrize("tie", ["buffers", "parameter"])
def test_module_state_is_matched_by_storage_not_by_name(tie):
    with pytest.raises(UnsupportedOpError, match=STATE) as err:
        streamize(_TiedBuffers(tie), _input())
    assert err.value.node == "mul_"


def test_an_augmented_assignment_whose_trace_promotes_the_dtype_is_refused():
    def f(m, x):
        a = (x * 10).to(torch.int8)
        a += (x * 0 + 120).to(torch.int32)         # in place it stays int8, and wraps
        return a.double()
    model = _net(f)
    with pytest.raises(UnsupportedOpError, match="keeps torch.int8") as err:
        streamize(model, _input())
    assert err.value.node.startswith("add")


def test_matmul_assignment_rebinds_the_name_and_writes_nothing():
    eye = torch.eye(C, dtype=torch.float64) * 2

    def f(m, x):
        h = x.transpose(1, 2)
        h @= eye
        return h.transpose(1, 2) + x
    assert_streams_like_untouched(f, "module")


def module_called_by_keyword(m, x):
    return m.act(input=x * 2)


def shape_readers_of_a_written_base(m, x):
    h = F.relu(x.transpose(1, 2), inplace=True).transpose(1, 2)
    return h + torch.zeros_like(x)               # reads only x's shape


def dead_reader_of_a_written_base(m, x):
    h = F.relu(x.transpose(1, 2), inplace=True)
    unused = (x * 2).abs()
    del unused
    return h.transpose(1, 2)


@pytest.mark.parametrize("f", [module_called_by_keyword, shape_readers_of_a_written_base, dead_reader_of_a_written_base],
                         ids=lambda f: f.__name__)
def test_what_does_not_read_the_written_values_is_not_refused(f):
    assert_streams_like_untouched(f)


def test_subpixel_rewrite_still_drops_dead_code():
    def f(m, x):
        unused = x.sum(2).sum() * 2                # a reduction over time, refused if it stayed
        del unused
        return m.up(x)
    assert_streams_like_untouched(f, subpixel_convtranspose=True)


@pytest.mark.parametrize("f,twin", [
    (lambda m, x: F.relu(m.conv(x), inplace=True), F.relu),
    (lambda m, x: torch.relu_(m.conv(x)), torch.relu),
    (lambda m, x: m.conv(x).relu_(), "relu"),
], ids=["inplace_flag", "function", "method"])
def test_an_in_place_activation_stays_next_to_its_conv(f, twin):
    res = assert_streams_like_untouched(f)
    nodes = list(res.export_steady(4).gm.graph.nodes)
    assert "clone" not in [n.target for n in nodes]          # a clone between the two hides the pair from a backend
    act = next(n for n in nodes if n.target == twin)
    assert act.kwargs.get("inplace") is not True


def test_the_overlap_of_interleaved_views_matches_a_byte_by_byte_check():
    from streamization.inplace import _overlap, _region
    a = torch.zeros(3, 4, 6, 8)
    pairs = torch.view_as_real(torch.zeros(2, 5, dtype=torch.complex64))
    views = [a, a[:, :, :, 0:4], a[:, :, :, 4:8], a[:, 0::2], a[:, 1::2], a.transpose(1, 3), a[0].unfold(1, 3, 2),
             a[..., 1:2].expand(3, 4, 6, 5), a.view(-1)[1::7], a.permute(3, 1, 2, 0)[2:5], a[1:1],
             pairs, pairs[..., 0], pairs[..., 1], torch.view_as_complex(pairs)[:1]]

    def touched(t):
        r, where = _region(t), {t.storage_offset() * t.element_size()}
        for d, s in zip(r.shape, r.stride):
            where = {w + i * s * r.itemsize for w in where for i in range(d)}
        return r.storage, {w + i for w in where for i in range(r.itemsize)}
    marks = [touched(v) for v in views]
    for v, (sv, bv) in zip(views, marks):
        for w, (sw, bw) in zip(views, marks):
            assert _overlap(_region(v), _region(w)) == (sv == sw and bool(bv & bw)), (_region(v), _region(w))


def test_views_that_meet_only_when_both_length_and_batch_grow_are_refused():
    def f(m, x):
        a = x * 2
        u, w = a[:-2][2:], a[..., 4:]              # at (3, C, 4) both are empty
        u.add_(1)
        return w + 0
    assert_refused(f, "add_", STALE, x=torch.randn(3, C, 4, dtype=torch.float64))
