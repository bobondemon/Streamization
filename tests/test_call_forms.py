"""Positive streaming tests for the `dim`-taking pointwise-family ops, in every spelling a user can write.

Mutation testing of `registry/handlers/pointwise.py` showed that `matmul`, `softmax`, `GLU`, `layer_norm`,
`cumsum` and the reductions were only ever exercised by their rejection paths (tests/test_error_paths.py):
no test streamed a model that *accepts* them. Each case here streams a model along a time axis the op does
not touch, using a different call form (module / `F.` / `torch.` / method; positional / keyword; negative dim),
since the handlers read their `dim` argument differently for each.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal

C, T = 4, 24


class _Fn(nn.Module):
    """Wraps `f(x)` in a module with an optional Conv1d in front, so that the op sees a streamed (delayed) input."""

    def __init__(self, f, conv=True):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1) if conv else nn.Identity()
        self.f = f

    def forward(self, x):
        return self.f(self.conv(x))


# x is [B, C, T] with time on the last dim; ops act on dim 1 (channels) or dim 0 where noted.
_ON_CHANNELS = {
    "softmax_module": nn.Softmax(dim=1),
    "softmax_module_neg": nn.Softmax(dim=-2),
    "softmax_F_kw": lambda x: F.softmax(x, dim=1),
    "softmax_F_pos": lambda x: F.softmax(x, 1),
    "softmax_torch": lambda x: torch.softmax(x, 1),
    "softmax_method": lambda x: x.softmax(1),
    "log_softmax_F": lambda x: F.log_softmax(x, dim=1),
    "glu_module": nn.GLU(dim=1),
    "glu_module_neg": nn.GLU(dim=-2),
    "glu_F_pos": lambda x: F.glu(x, 1),
    "glu_F_kw": lambda x: F.glu(x, dim=1),
    "cumsum_torch_pos": lambda x: torch.cumsum(x, 1),
    "cumsum_torch_kw": lambda x: torch.cumsum(x, dim=1),
    "cumsum_method": lambda x: x.cumsum(1),
    "cumsum_method_neg": lambda x: x.cumsum(dim=-2),
    "sum_pos": lambda x: x.sum(1),
    "sum_kw_keepdim": lambda x: x.sum(dim=1, keepdim=True),
    "sum_torch_tuple": lambda x: torch.sum(x, (0, 1)),
    "mean_pos": lambda x: x.mean(1),
    "mean_kw_keepdim": lambda x: torch.mean(x, dim=1, keepdim=True),
    "amax": lambda x: torch.amax(x, dim=1),
    "amin_keepdim": lambda x: torch.amin(x, 1, True),
    "prod": lambda x: x.prod(1),
    "var": lambda x: x.var(dim=1),
    "std_keepdim": lambda x: x.std(1, keepdim=True),
    "max_dim": lambda x: x.max(dim=1)[0],
    "min_pos": lambda x: torch.min(x, 1)[0],
    "argmax": lambda x: x.argmax(1).float(),
    "logsumexp": lambda x: torch.logsumexp(x, 1),
    "cat_pos": lambda x: torch.cat([x, x * 2], 1),
    "cat_kw": lambda x: torch.cat([x, x * 2], dim=1),
    "cat_neg": lambda x: torch.cat((x, x * 2), dim=-2),
    "concat_alias": lambda x: torch.concat([x, x], dim=1),
    "stack_dim0": lambda x: torch.stack([x, x * 2], dim=0),
    "stack_dim1": lambda x: torch.stack([x, x * 2], dim=1),
    "layer_norm_fn_pos": lambda x: F.layer_norm(x.transpose(1, 2), (C,)).transpose(1, 2),
    "layer_norm_fn_kw": lambda x: F.layer_norm(x.transpose(1, 2), normalized_shape=(C,)).transpose(1, 2),
    "layer_norm_fn_int": lambda x: F.layer_norm(x.transpose(1, 2), [C]).transpose(1, 2),
    "layer_norm_fn_affine": lambda x: F.layer_norm(
        x.transpose(1, 2), (C,), torch.linspace(0.5, 1.5, C), torch.linspace(-1, 1, C)).transpose(1, 2),
    "batch_norm_fn": lambda x: F.batch_norm(x, torch.zeros(C), torch.ones(C), training=False),
    "batch_norm_fn_affine": lambda x: F.batch_norm(
        x, torch.linspace(-1, 1, C), torch.linspace(0.5, 2, C), torch.linspace(0.5, 1.5, C), torch.linspace(-1, 1, C),
        False),
}


@pytest.mark.parametrize("name", list(_ON_CHANNELS))
def test_op_on_a_non_time_dim_streams_exactly(name):
    f = _ON_CHANNELS[name]
    torch.manual_seed(0)
    assert_streams_equal(_Fn(f), torch.randn(2, C, T) * 3)


# time-major [B, T, C] inputs: matmul on the trailing dims leaves the time dim alone.
def _time_major(f):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(C, C, 3, padding=1)
            self.w = nn.Parameter(torch.randn(C, 5))
            self.v = nn.Parameter(torch.randn(5))

        def forward(self, x):                                   # x: [B, C, T] -> [B, T, C]
            return f(self, self.conv(x).transpose(1, 2))
    return M()


_MATMULS = {
    "operator": lambda m, y: y @ m.w,
    "torch_fn": lambda m, y: torch.matmul(y, m.w),
    "method": lambda m, y: y.matmul(m.w),
    "dunder": lambda m, y: y.__matmul__(m.w),
    "vector_rhs": lambda m, y: y @ m.w @ m.v,
    "constant_lhs": lambda m, y: m.w.T @ y.transpose(1, 2),       # [5,C] @ [B,C,T]: time stays the last dim
    "both_time": lambda m, y: (y.unsqueeze(2) @ y.unsqueeze(-1)).flatten(1),   # [B,T,1,C] @ [B,T,C,1]
}


@pytest.mark.parametrize("name", list(_MATMULS))
def test_matmul_forms_stream_exactly(name):
    torch.manual_seed(1)
    assert_streams_equal(_time_major(_MATMULS[name]), torch.randn(2, C, T))


# --- matmul: what it must refuse (the accept side is above) ---------------------------------------------------
from streamization import streamize                                     # noqa: E402
from streamization.errors import StreamizationError                      # noqa: E402


class _Mm(nn.Module):
    def __init__(self, f, c=C):
        super().__init__()
        self.lin = nn.Linear(c, c)
        self.f = f
        self.w = nn.Parameter(torch.randn(T, 3))
        self.u = nn.Parameter(torch.randn(3, T))

    def forward(self, x):
        return self.f(self, self.lin(x))


_MATMUL_REJECTS = {
    # (time as the contracted dim against a time-free operand never reaches the handler: the operand would need a
    # fixed length, which the axis probe's length change rejects first -- "fails when the sequence length changes".)
    # both operands carry time, and it sits in a matrix dim: a frame would meet every other frame
    "both_mix_time": (lambda m, y: y @ y.transpose(-1, -2), (2, T, C), 1, "mixes the time axis"),
    "both_mix_time_rank2": (lambda m, y: y @ y.T, (T, C), 0, "mixes the time axis"),
}


@pytest.mark.parametrize("name", list(_MATMUL_REJECTS))
def test_matmul_that_mixes_or_contracts_time_is_rejected(name):
    f, shape, time_dim, message = _MATMUL_REJECTS[name]
    model = _Mm(f)
    x = torch.randn(*shape)
    batch_dim = 0 if len(shape) == 3 and time_dim != 0 else None
    with pytest.raises(StreamizationError, match=message) as e:
        streamize(torch.fx.symbolic_trace(model), x, time_dim, batch_dim=batch_dim)
    assert e.value.node, "the error must name the offending node"


def test_matmul_with_time_on_a_batch_dim_of_both_operands_streams_exactly():
    """[B, T, 1, C] @ [B, T, C, 1]: time is a batch dim of both operands, aligned: a SYNC of two pointwise inputs."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Conv1d(C, C, 3, padding=1)
            self.b = nn.Conv1d(C, C, 5, padding=2)         # different look-ahead: forces the sync state

        def forward(self, x):
            p = self.a(x).transpose(1, 2).unsqueeze(2)
            q = self.b(x).transpose(1, 2).unsqueeze(-1)
            return p @ q

    res, _ = assert_streams_equal(M(), torch.randn(2, C, T))
    assert [s for s in res.state_specs if s.role == "sync"], "the earlier operand must be held back to meet the later"


# --- functional convolutions, in the spellings the registry installs separately -------------------------------
class _FnConv(nn.Module):
    def __init__(self, f, w_shape, bias=True):
        super().__init__()
        self.w = nn.Parameter(torch.randn(*w_shape) * 0.5)
        self.b = nn.Parameter(torch.randn(w_shape[1] if "transpose" in f.__name__ else w_shape[0])) \
            if bias else None
        self.f = f

    def forward(self, x):
        return self.f(self, x)


_FN_CONVS_1D = {
    "torch_conv1d": lambda m, x: torch.conv1d(x, m.w, m.b, 1, 1),
    "torch_conv1d_kw": lambda m, x: torch.conv1d(x, m.w, bias=m.b, stride=2, padding=2, dilation=2),
    "F_conv1d": lambda m, x: F.conv1d(x, m.w, m.b, padding=1),
    "F_conv1d_stride": lambda m, x: F.conv1d(x, m.w, m.b, 2, 1),
    "F_conv1d_nobias": lambda m, x: F.conv1d(x, m.w, None, 1, 1),
    "torch_conv_transpose1d": lambda m, x: torch.conv_transpose1d(x, m.w, m.b, 2),
    "F_conv_transpose1d": lambda m, x: F.conv_transpose1d(x, m.w, m.b, stride=2),
}
_FN_CONVS_2D = {
    "torch_conv2d": lambda m, x: torch.conv2d(x, m.w, m.b, 1, (1, 0)),
    "F_conv2d_kw": lambda m, x: F.conv2d(x, m.w, m.b, stride=(1, 2), padding=(1, 1)),
    "torch_conv_transpose2d": lambda m, x: torch.conv_transpose2d(x, m.w, m.b, (1, 2)),
    "F_conv_transpose2d": lambda m, x: F.conv_transpose2d(x, m.w, m.b, stride=(1, 2)),
}


def _conv_cases(table):
    for name, f in table.items():
        yield pytest.param(name, f, id=name)


@pytest.mark.parametrize("name,f", _conv_cases(_FN_CONVS_1D))
def test_functional_conv1d_forms_stream_exactly(name, f):
    torch.manual_seed(2)
    transposed = "transpose" in name
    w_shape = (C, 3, 3) if transposed else (3, C, 3)
    f.__name__ = name                                       # _FnConv picks the bias size from the name
    assert_streams_equal(_FnConv(f, w_shape), torch.randn(2, C, T))


@pytest.mark.parametrize("name,f", _conv_cases(_FN_CONVS_2D))
def test_functional_conv2d_forms_stream_exactly(name, f):
    torch.manual_seed(3)
    transposed = "transpose" in name
    w_shape = (C, 3, 3, 2) if transposed else (3, C, 3, 2)
    f.__name__ = name
    assert_streams_equal(_FnConv(f, w_shape), torch.randn(1, C, 5, T), time_dim=-1)


# --- slicing / indexing: the eager (`getitem`) and exported (`aten.slice`, `aten.select`) spellings ---------------
from streamization import Kind, export_for_streaming                       # noqa: E402,F811


class _Pre(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.conv = nn.Conv1d(C, C, 3, padding=1)
        self.f = f

    def forward(self, x):
        return self.f(self.conv(x))


# x: [B, C, T]; every slice here is on a non-time dim or is a head/tail crop of time
_SLICES_OK = {
    "channels_prefix": lambda x: x[:, :2],
    "channels_step": lambda x: x[:, ::2],
    "channels_neg": lambda x: x[:, -3:-1],
    "batch_slice": lambda x: x[1:],
    "ellipsis_channels": lambda x: x[..., 1:3, :],
    "select_channel": lambda x: x[:, 1],
    "select_channel_neg": lambda x: x[:, -1],
    "select_batch": lambda x: x[0],
    "crop_head": lambda x: x[..., 3:],
    "crop_head_1": lambda x: x[:, :, 1:],
    "crop_tail": lambda x: x[..., :-2],
    "crop_tail_other": lambda x: x[:, :, :-5],
    "crop_head_and_channels": lambda x: x[:, :2, 2:],
    "full_slice": lambda x: x[:, :, :],
    "time_step_one": lambda x: x[..., ::1],
}


@pytest.mark.parametrize("name", list(_SLICES_OK))
@pytest.mark.parametrize("path", ["fx", "export"])
def test_slice_forms_stream_exactly(name, path):
    torch.manual_seed(4)
    model = _Pre(_SLICES_OK[name]).eval()
    x = torch.randn(2, C, T)
    gm = export_for_streaming(model, x, -1, 0) if path == "export" else None
    assert_streams_equal(model, x, gm=gm)


_SLICES_BAD = {
    "head_suffix": (lambda x: x[..., -4:], "suffix"),
    "tail_prefix": (lambda x: x[..., :4], "prefix"),
    "tail_prefix_zero": (lambda x: x[..., :1], "prefix"),
    "stride_time": (lambda x: x[..., ::2], "strided"),
    "both_bounds": (lambda x: x[..., 2:-2], "both start and stop"),
    "select_time": (lambda x: x[..., 3], "removes it"),
}


@pytest.mark.parametrize("name", list(_SLICES_BAD))
@pytest.mark.parametrize("path", ["fx", "export"])
def test_slice_of_time_that_cannot_stream_is_rejected_by_name(name, path):
    f, message = _SLICES_BAD[name]
    model = _Pre(f).eval()
    x = torch.randn(2, C, T)
    gm = export_for_streaming(model, x, -1, 0) if path == "export" else torch.fx.symbolic_trace(model)
    with pytest.raises(StreamizationError, match=message) as e:
        streamize(gm, x, -1, batch_dim=0)
    assert e.value.node


def test_crop_kinds_are_what_the_analysis_records():
    x = torch.randn(1, C, T)
    for f, kind in ((lambda y: y[..., 3:], Kind.CROP_HEAD), (lambda y: y[..., :-3], Kind.CROP_TAIL)):
        res = streamize(torch.fx.symbolic_trace(_Pre(f).eval()), x, -1, batch_dim=0)
        crops = [i.spec for i in res.analysis.analysis.infos.values() if i.spec is not None and i.spec.kind == kind]
        assert len(crops) == 1 and crops[0].crop == 3


# --- pooling ---------------------------------------------------------------------------------------------------
_POOLS_1D = {
    "avg_module": nn.AvgPool1d(3, 1, 1),
    "avg_module_no_pad_count": nn.AvgPool1d(3, 1, 0, count_include_pad=False),
    "avg_module_stride": nn.AvgPool1d(4, 2),
    "max_module": nn.MaxPool1d(3, 1, 1),
    "max_module_dilated": nn.MaxPool1d(3, 1, 1, dilation=2),
    "max_module_stride": nn.MaxPool1d(2),
    "avg_F_pos": lambda x: F.avg_pool1d(x, 3, 1, 1),
    "avg_F_kw": lambda x: F.avg_pool1d(x, kernel_size=3, stride=1, padding=0, count_include_pad=False),
    "max_F_pos": lambda x: F.max_pool1d(x, 3, 1, 1),
    "max_F_kw": lambda x: F.max_pool1d(x, kernel_size=3, stride=2, padding=1, dilation=1),
    "max_F_dilation": lambda x: F.max_pool1d(x, 3, 1, 1, 2),
    "avg_torch": lambda x: torch.avg_pool1d(x, 3, 1, 1),
}


@pytest.mark.parametrize("name", list(_POOLS_1D))
def test_pool_forms_stream_exactly(name):
    torch.manual_seed(5)
    f = _POOLS_1D[name]
    assert_streams_equal(_Pre(f), torch.randn(2, C, T))


_POOLS_2D = {
    "avg_module": nn.AvgPool2d((1, 3), (1, 1), (0, 1)),
    "avg_module_no_pad_count": nn.AvgPool2d((2, 3), (1, 1), 0, count_include_pad=False),
    "max_module": nn.MaxPool2d((2, 3), (1, 1), (0, 1)),
    "max_F_kw": lambda x: F.max_pool2d(x, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1)),
    "avg_F_kw": lambda x: F.avg_pool2d(x, (1, 3), (1, 1), 0, count_include_pad=False),
}


@pytest.mark.parametrize("name", list(_POOLS_2D))
def test_pool2d_forms_stream_exactly(name):
    torch.manual_seed(6)
    f = _POOLS_2D[name]

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(2, 2, (1, 3), padding=(0, 1))
            self.f = f

        def forward(self, x):
            return self.f(self.c(x))
    assert_streams_equal(M(), torch.randn(1, 2, 4, T))


# --- convolution padding spellings -----------------------------------------------------------------------------
_CONV_PADDINGS = {
    "same_odd": dict(kernel_size=5, padding="same"),
    "same_dilated": dict(kernel_size=3, padding="same", dilation=2),
    "valid_str": dict(kernel_size=3, padding="valid"),
    "int": dict(kernel_size=5, padding=2),
    "asym_zero_pad_stride": dict(kernel_size=4, padding=1, stride=2),
    "groups": dict(kernel_size=3, padding=1, groups=2),
    "dilation_stride": dict(kernel_size=3, padding=2, dilation=2, stride=2),
}


@pytest.mark.parametrize("name", list(_CONV_PADDINGS))
@pytest.mark.parametrize("path", ["module", "functional"])
def test_conv1d_padding_spellings_stream_exactly(name, path):
    torch.manual_seed(7)
    kw = _CONV_PADDINGS[name]
    conv = nn.Conv1d(C, C, **kw)
    if path == "module":
        model = _Fn(conv, conv=False)
    else:
        f = lambda x: F.conv1d(x, conv.weight, conv.bias, stride=conv.stride, padding=kw["padding"],   # noqa: E731
                               dilation=conv.dilation, groups=conv.groups)
        model = _Fn(f, conv=False)
        model.keep = conv                   # registers the weights as parameters of the traced module
    assert_streams_equal(model, torch.randn(2, C, T))


@pytest.mark.parametrize("f", [
    nn.AvgPool1d(3, 1, 1, count_include_pad=False),
    lambda x: F.avg_pool1d(x, 3, 1, 1, False, False),
    lambda x: F.avg_pool1d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False),
], ids=["module", "F_pos", "F_kw"])
def test_avgpool_without_pad_count_over_padded_time_is_rejected(f):
    """The divisor at the edges would depend on how much padding a frame saw: not chunk-invariant."""
    model = _Pre(f).eval()
    with pytest.raises(StreamizationError, match="count_include_pad=False") as e:
        streamize(torch.fx.symbolic_trace(model), torch.randn(2, C, T), -1, batch_dim=0)
    assert e.value.node
