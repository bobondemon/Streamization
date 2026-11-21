"""Models that must be rejected with a clear error naming the offending node."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from streamization import AxisTrackingError, UnsupportedOpError

from . import Seq, randn, register


def _fn(f):
    class M(nn.Module):
        def forward(self, x):
            return f(x)
    return M


@register("bad_softmax_over_time", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_softmax_over_time():
    return _fn(lambda x: F.softmax(x, dim=-1))()


@register("bad_mean_over_time", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_mean_over_time():
    return _fn(lambda x: x - x.mean(dim=2, keepdim=True))()


@register("bad_global_reduction", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_global_reduction():
    return _fn(lambda x: x / x.abs().max())()


@register("bad_bidirectional_gru", randn(1, 20, 2), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_bidirectional_gru():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(2, 3, batch_first=True, bidirectional=True)

        def forward(self, x):
            return self.g(x)[0]
    return M()


@register("bad_maxpool_ceil_mode", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_maxpool_ceil_mode():
    return Seq(nn.MaxPool1d(3, stride=2, ceil_mode=True))


@register("bad_avgpool_count_include_pad", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_avgpool_count_include_pad():
    return Seq(nn.AvgPool1d(3, stride=1, padding=1, count_include_pad=False))


@register("bad_linear_interpolation", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_linear_interpolation():
    return Seq(nn.Upsample(scale_factor=2, mode="linear"))


@register("bad_attention", randn(1, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_attention():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.att = nn.MultiheadAttention(4, 2, batch_first=True)

        def forward(self, x):
            return self.att(x, x, x)[0]
    return M()


@register("bad_flatten_time", randn(1, 2, 20), expect_error=AxisTrackingError, tags={"unsupported"})
def bad_flatten_time():
    return Seq(nn.Flatten(1), nn.Linear(40, 3))


@register("bad_positional_arange", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_positional_arange():
    return _fn(lambda x: x + torch.arange(x.size(-1)))()


@register("bad_linear_over_time", randn(1, 2, 20), expect_error=AxisTrackingError, tags={"unsupported"})
def bad_linear_over_time():
    return Seq(nn.Linear(20, 20))


@register("bad_groupnorm", randn(1, 4, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_groupnorm():
    return Seq(nn.Conv1d(4, 4, 3, padding=1), nn.GroupNorm(2, 4))


@register("bad_adaptive_pool", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_adaptive_pool():
    return Seq(nn.AdaptiveAvgPool1d(4))


@register("bad_strided_time_slice", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_strided_time_slice():
    return _fn(lambda x: x[..., ::2])()


@register("bad_time_prefix_slice", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_time_prefix_slice():
    return _fn(lambda x: x[..., :5])()


@register("bad_batchnorm_training", randn(4, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_batchnorm_training():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(2)

        def forward(self, x):
            return self.bn(x)

        def eval(self):       # stays in training mode on purpose
            return self
    return M()


@register("bad_cat_along_time", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_cat_along_time():
    return _fn(lambda x: torch.cat([x, x], dim=-1))()


@register("bad_unknown_op", randn(1, 2, 20), expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_unknown_op():
    return _fn(lambda x: torch.cummax(x, dim=1)[0])()


@register("bad_final_hidden_reuse", randn(1, 20, 2), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_final_hidden_reuse():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(2, 3, batch_first=True)

        def forward(self, x):
            y, h = self.g(x)
            return y + h.transpose(0, 1)
    return M()


@register("bad_lstm_cell", randn(1, 20, 2), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported"})
def bad_lstm_cell():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.GRUCell(2, 3)

        def forward(self, x):
            return self.cell(x[:, 0])
    return M()


@register("bad_rnn_over_folded_time", randn(2, 20, 3, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_rnn_over_folded_time():
    """Time folded into the batch-major rows, then an RNN that runs *along* those rows."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(4, 4)                       # (seq, batch, H): seq = the folded B*T rows

        def forward(self, x):
            B, T, Fq, C = x.shape
            y, _ = self.g(x.reshape(B * T, Fq, C))
            return y.reshape(B, T, Fq, C)
    return M()


@register("bad_folded_output", randn(2, 20, 3), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_folded_output():
    """Returns the (B*T, F) rows: batch-major, so chunks cannot be concatenated back into them."""
    return _fn(lambda x: torch.tanh(x.reshape(-1, x.shape[2])))()


@register("bad_folded_sync", randn(2, 20, 3), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_folded_sync():
    """Two folds at different lags added while folded: the delay line would have to be batch-major."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(3, 3, 3, padding=1)      # one frame of lookahead

        def forward(self, x):                           # (B, T, F)
            B, T, Fq = x.shape
            y = self.c(x.transpose(1, 2)).transpose(1, 2)
            s = x.reshape(B * T, Fq) + y.reshape(B * T, Fq)
            return s.reshape(B, T, Fq)
    return M()


@register("bad_rnn_over_time_major_fold", randn(2, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_rnn_over_time_major_fold():
    """Time folded time-major into (T*B) rows, then an RNN that runs *along* those rows (batch items interleaved)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(4, 4)                       # (seq, batch, H): seq = the folded T*B rows

        def forward(self, x):                           # (B, T, C)
            B, T, C = x.shape
            y, _ = self.g(x.transpose(0, 1).reshape(T * B, 1, C))
            return y.reshape(T, B, C).transpose(0, 1)
    return M()


@register("bad_conv_over_time_major_fold", randn(2, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_conv_over_time_major_fold():
    """A conv along the time-major (T*B) rows: its kernel would mix the batch items of neighbouring frames."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x):                           # (B, T, C)
            B, T, C = x.shape
            rows = x.transpose(0, 1).reshape(T * B, C)
            y = self.c(rows.t().unsqueeze(0)).squeeze(0).t()
            return y.reshape(T, B, C).transpose(0, 1)
    return M()


@register("bad_fold_order_swapped", randn(2, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_fold_order_swapped():
    """Folds time-major ((t, b) rows) but unfolds as if batch-major: the shapes agree, the rows do not."""
    class M(nn.Module):
        def forward(self, x):                           # (B, T, C)
            B, T, C = x.shape
            return torch.tanh(x.transpose(0, 1).reshape(T * B, C)).reshape(B, T, C)
    return M()


@register("bad_mixed_fold_orders", randn(2, 20, 4), time_dim=1, expect_error=UnsupportedOpError, tags={"unsupported", "fold"})
def bad_mixed_fold_orders():
    """A batch-major and a time-major fold of the same tensor added row by row: same shape, different frames."""
    class M(nn.Module):
        def forward(self, x):                           # (B, T, C)
            B, T, C = x.shape
            s = x.reshape(B * T, C) + x.transpose(0, 1).reshape(T * B, C)
            return s.reshape(B, T, C)
    return M()
