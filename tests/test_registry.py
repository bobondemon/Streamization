import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import Kind, UnsupportedOpError, AxisTrackingError
from helpers import classify, spec_of


class Seq(nn.Module):
    def __init__(self, *mods):
        super().__init__()
        self.body = nn.Sequential(*mods)

    def forward(self, x):
        return self.body(x)


def test_conv1d_spec_fields():
    gm, infos = classify(nn.Conv1d(2, 4, 5, stride=2, padding=3, dilation=2), torch.randn(1, 2, 40))
    s = spec_of(infos, "body") if "body" in infos else next(i.spec for i in infos.values() if i.spec.kind is Kind.WINDOW)
    assert s.kind is Kind.WINDOW and s.k_eff == 9 and s.s == 2 and s.pl == 3 and s.pr == 3 and s.kernel_index == 0


def test_conv_same_padding_split():
    gm, infos = classify(Seq(nn.Conv1d(1, 1, 4, padding="same")), torch.randn(1, 1, 30))
    s = spec_of(infos, "body_0")
    assert (s.pl, s.pr) == (1, 2)


def test_conv2d_time_on_h_and_w():
    m = nn.Conv2d(1, 2, (3, 5), stride=(1, 2), padding=(1, 2))
    _, infos = classify(Seq(m), torch.randn(1, 1, 20, 16), time_dim=2)
    s = spec_of(infos, "body_0")
    assert (s.k_eff, s.s, s.pl, s.kernel_index) == (3, 1, 1, 0)
    _, infos = classify(Seq(m), torch.randn(1, 1, 16, 20), time_dim=3)
    s = spec_of(infos, "body_0")
    assert (s.k_eff, s.s, s.pl, s.kernel_index) == (5, 2, 2, 1)


def test_maxpool_pad_value_and_avgpool_error():
    _, infos = classify(Seq(nn.MaxPool1d(3, stride=2, padding=1)), torch.randn(1, 2, 30))
    s = spec_of(infos, "body_0")
    assert s.pad_value == float("-inf") and (s.k_eff, s.s, s.pl) == (3, 2, 1)
    with pytest.raises(UnsupportedOpError, match="count_include_pad"):
        classify(Seq(nn.AvgPool1d(3, padding=1, count_include_pad=False)), torch.randn(1, 2, 30))
    with pytest.raises(UnsupportedOpError, match="ceil_mode"):
        classify(Seq(nn.MaxPool1d(3, ceil_mode=True)), torch.randn(1, 2, 30))


def test_pad_fn_spec():
    class M(nn.Module):
        def forward(self, x):
            return F.pad(x, (2, 0), value=1.5)

    _, infos = classify(M(), torch.randn(1, 2, 30))
    s = spec_of(infos, "pad")
    assert s.kind is Kind.WINDOW and (s.pl, s.pr, s.pad_value) == (2, 0, 1.5)


class _FnMod(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


# Bounded state and finite delay, so streamable in principle: the refusal must say the op is
# not implemented yet, not that it can never stream.
@pytest.mark.parametrize("model", [
    _FnMod(lambda x: F.pad(x, (2, 2), mode="reflect")),
    _FnMod(lambda x: F.pad(x, (2, 0), mode="replicate")),
    _FnMod(lambda x: F.pad(x, (0, 2), mode="circular")),
    Seq(nn.ReflectionPad1d(2)), Seq(nn.ReplicationPad1d(2)),
    Seq(nn.MaxPool1d(3, ceil_mode=True)),
    Seq(nn.AvgPool1d(3, padding=1, count_include_pad=False)),
    _FnMod(lambda x: torch.stft(x.flatten(0, 1), 8, 4, return_complex=True)),
], ids=["reflect", "replicate", "circular_right", "ReflectionPad1d", "ReplicationPad1d", "ceil_mode",
        "count_include_pad", "stft"])
def test_not_yet_implemented_refusals_say_so(model):
    with pytest.raises(UnsupportedOpError, match="not supported in v1") as e:
        classify(model, torch.randn(1, 2, 30))
    assert "not streamable" not in str(e.value)


# A circular left pad copies the last frames of the sequence: the first output needs the whole stream.
@pytest.mark.parametrize("model", [
    _FnMod(lambda x: F.pad(x, (1, 1), mode="circular")), Seq(nn.CircularPad1d(1)),
], ids=["circular", "CircularPad1d"])
def test_circular_left_pad_is_not_streamable(model):
    with pytest.raises(UnsupportedOpError, match="not streamable"):
        classify(model, torch.randn(1, 2, 30))


def test_convt_and_upsample_specs():
    _, infos = classify(Seq(nn.ConvTranspose1d(2, 2, 4, stride=2, padding=1, output_padding=1), nn.Upsample(scale_factor=3)),
                        torch.randn(1, 2, 10))
    ct, up = spec_of(infos, "body_0"), spec_of(infos, "body_1")
    assert ct.kind is Kind.CONVT and (ct.k_eff, ct.s, ct.p, ct.op) == (4, 2, 1, 1)
    assert up.kind is Kind.UPSAMPLE and up.f == 3
    with pytest.raises(UnsupportedOpError, match="linear"):
        classify(Seq(nn.Upsample(scale_factor=2, mode="linear")), torch.randn(1, 2, 10))


def test_rnn_specs_and_errors():
    _, infos = classify(Seq(nn.GRU(3, 4, batch_first=True)), torch.randn(2, 10, 3), time_dim=1)
    s = spec_of(infos, "body_0")
    assert s.kind is Kind.RNN and s.batch_first and s.extra["outputs"] == [1, None]
    _, infos = classify(Seq(nn.LSTM(3, 4)), torch.randn(10, 2, 3), time_dim=0)
    assert spec_of(infos, "body_0").extra["outputs"] == [0, (None, None)]
    with pytest.raises(UnsupportedOpError, match="bidirectional"):
        classify(Seq(nn.GRU(3, 4, bidirectional=True)), torch.randn(10, 2, 3), time_dim=0)
    with pytest.raises(UnsupportedOpError, match="time axis 1"):
        classify(Seq(nn.GRU(3, 4, batch_first=True)), torch.randn(10, 2, 3), time_dim=0)


def test_forbidden_ops_name_node():
    class M(nn.Module):
        def forward(self, x):
            return F.softmax(x, dim=-1)

    with pytest.raises(UnsupportedOpError) as ei:
        classify(M(), torch.randn(1, 2, 30))
    assert ei.value.node == "softmax"

    class M2(nn.Module):
        def forward(self, x):
            return x.mean()

    with pytest.raises(UnsupportedOpError, match="reduction"):
        classify(M2(), torch.randn(1, 2, 30))

    class Att(nn.Module):
        def __init__(self):
            super().__init__()
            self.mha = nn.MultiheadAttention(4, 2, batch_first=True)

        def forward(self, x):
            return self.mha(x, x, x)[0]

    with pytest.raises(UnsupportedOpError, match="attention"):
        classify(Att(), torch.randn(1, 10, 4), time_dim=1)

    with pytest.raises(UnsupportedOpError, match="BatchNorm"):
        classify(Seq(nn.BatchNorm1d(2)).train(), torch.randn(4, 2, 30))


def test_linear_over_time_is_error_and_on_channels_is_pointwise():
    with pytest.raises((UnsupportedOpError, AxisTrackingError)):
        classify(Seq(nn.Linear(30, 30)), torch.randn(1, 2, 30))
    _, infos = classify(Seq(nn.Linear(2, 5)), torch.randn(1, 30, 2), time_dim=1)
    assert spec_of(infos, "body_0").kind is Kind.POINTWISE
