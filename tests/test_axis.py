import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import Kind, UnsupportedOpError, AxisTrackingError
from helpers import classify, spec_of


def test_layout_chain_tracks_time():
    class M(nn.Module):
        def forward(self, x):             # (B, C, T)
            y = x.transpose(1, 2)         # (B, T, C)
            y = y.unsqueeze(1)            # (B, 1, T, C)
            y = y.permute(0, 3, 2, 1)     # (B, C, T, 1)
            y = y.squeeze(-1)             # (B, C, T)
            B, C, T = y.shape
            y = y.reshape(B, C, T)
            return y.contiguous()

    _, infos = classify(M(), torch.randn(2, 3, 20))
    assert spec_of(infos, "transpose").out_time_dim == 1
    assert spec_of(infos, "unsqueeze").out_time_dim == 2
    assert spec_of(infos, "permute").out_time_dim == 2
    assert spec_of(infos, "squeeze").out_time_dim == 2
    assert spec_of(infos, "reshape").kind is Kind.LAYOUT and spec_of(infos, "reshape").extra.get("rewrite_time_size")
    assert infos["squeeze"].batch_dim == 0


def test_flatten_merging_time_is_error():
    class M(nn.Module):
        def forward(self, x):
            return x.flatten(1)

    with pytest.raises(AxisTrackingError):
        classify(M(), torch.randn(2, 3, 20))


def test_getitem_crop_and_errors():
    class Head(nn.Module):
        def forward(self, x):
            return x[..., 2:]

    class Tail(nn.Module):
        def forward(self, x):
            return x[:, :, :-3]

    class Bad(nn.Module):
        def forward(self, x):
            return x[..., ::2]

    class Bad2(nn.Module):
        def forward(self, x):
            return x[..., 0]

    _, infos = classify(Head(), torch.randn(2, 3, 20))
    assert spec_of(infos, "getitem").kind is Kind.CROP_HEAD and spec_of(infos, "getitem").crop == 2
    _, infos = classify(Tail(), torch.randn(2, 3, 20))
    assert spec_of(infos, "getitem").kind is Kind.CROP_TAIL and spec_of(infos, "getitem").crop == 3
    with pytest.raises(UnsupportedOpError, match="strided"):
        classify(Bad(), torch.randn(2, 3, 20))
    with pytest.raises(UnsupportedOpError, match="integer indexing"):
        classify(Bad2(), torch.randn(2, 3, 20))


def test_reduction_over_non_time_dim_is_pointwise():
    class M(nn.Module):
        def forward(self, x):              # (B, C, T, Fq)
            return x.mean(dim=-1) + x.amax(dim=1).sum(dim=-1).unsqueeze(1)

    _, infos = classify(M(), torch.randn(2, 3, 20, 8), time_dim=2)
    assert spec_of(infos, "mean").kind is Kind.POINTWISE and spec_of(infos, "mean").out_time_dim == 2
    assert spec_of(infos, "add").kind is Kind.SYNC


def test_constant_varying_along_time_is_error():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.randn(1, 1, 20))

        def forward(self, x):
            return x + self.pos

    with pytest.raises((UnsupportedOpError, AxisTrackingError)):
        classify(M(), torch.randn(2, 3, 20))


def test_dynamic_time_length_only_for_view():
    class Ok(nn.Module):
        def forward(self, x):
            return x.view(x.size(0), -1, x.size(-1))

    class Bad(nn.Module):
        def forward(self, x):
            return x * x.size(-1)

    _, infos = classify(Ok(), torch.randn(2, 3, 20))
    assert spec_of(infos, "view").kind is Kind.LAYOUT
    with pytest.raises(UnsupportedOpError, match="dynamic time length"):
        classify(Bad(), torch.randn(2, 3, 20))


def test_dynamic_time_length_survives_int_arithmetic():
    class Bad(nn.Module):
        def forward(self, x):
            return x * (x.size(-1) // 2)

    class Ok(nn.Module):
        def forward(self, x):
            B, C, T = x.shape
            return x.view(B, 2, C // 2, T)

    with pytest.raises(UnsupportedOpError, match="dynamic time length from 'floordiv'"):
        classify(Bad(), torch.randn(1, 2, 20))
    _, infos = classify(Ok(), torch.randn(2, 4, 20))
    assert spec_of(infos, "floordiv").extra["dyn_time"] is False
    assert spec_of(infos, "view").kind is Kind.LAYOUT and spec_of(infos, "view").out_time_dim == 3


def test_rnn_tuple_outputs_and_final_state():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(3, 4, batch_first=True)

        def forward(self, x):
            y, h = self.g(x)
            return y, h

    class Bad(M):
        def forward(self, x):
            y, h = self.g(x)
            return y + h[-1].unsqueeze(1)

    _, infos = classify(M(), torch.randn(2, 20, 3), time_dim=1)
    assert spec_of(infos, "getitem").kind is Kind.LAYOUT and spec_of(infos, "getitem").out_time_dim == 1
    assert spec_of(infos, "getitem_1").kind is Kind.CONST and spec_of(infos, "getitem_1").extra["final_state"]
    with pytest.raises(UnsupportedOpError, match="final RNN state"):
        classify(Bad(), torch.randn(2, 20, 3), time_dim=1)


def test_batch_axis_tracking():
    class M(nn.Module):
        def forward(self, x):
            return x.transpose(0, 2)

    _, infos = classify(M(), torch.randn(2, 3, 20))
    assert infos["transpose"].batch_dim == 2 and infos["transpose"].out_time_dim == 0


def test_shape_prop_failure_names_node():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(20, 20)

        def forward(self, x):
            return self.l(x)

    with pytest.raises(AxisTrackingError) as ei:
        classify(M(), torch.randn(2, 3, 20))
    assert ei.value.node == "l"
