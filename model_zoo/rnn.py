"""Recurrent models (RNN / GRU / LSTM) alone and combined with convolutions."""
import torch
import torch.nn as nn

from . import randn, register


class RNNHead(nn.Module):
    def __init__(self, rnn, out):
        super().__init__()
        self.rnn = rnn
        self.out = out

    def forward(self, x):
        y, _ = self.rnn(x)
        return self.out(y)


@register("gru_batch_first", randn(2, 40, 3), time_dim=1, tags={"rnn"})
def gru_batch_first():
    return RNNHead(nn.GRU(3, 5, batch_first=True), nn.Linear(5, 2))


@register("lstm_time_first_2layers", randn(40, 2, 3), time_dim=0, batch_dim=1, tags={"rnn"})
def lstm_time_first_2layers():
    return RNNHead(nn.LSTM(3, 4, num_layers=2), nn.Linear(4, 1))


@register("rnn_tanh_returns_hn", randn(2, 30, 3), time_dim=1, tags={"rnn", "hn"})
def rnn_tanh_returns_hn():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.RNN(3, 4, num_layers=2, nonlinearity="relu", batch_first=True)

        def forward(self, x):
            y, h = self.rnn(x)
            return y, h
    return M()


@register("lstm_returns_state_tuple", randn(1, 30, 3), time_dim=1, tags={"rnn", "hn"})
def lstm_returns_state_tuple():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(3, 4, batch_first=True)

        def forward(self, x):
            y, (h, c) = self.rnn(x)
            return y * 2, (h, c)
    return M()


@register("gru_unbatched", randn(30, 3), time_dim=0, batch_dim=None, tags={"rnn", "unbatched"})
def gru_unbatched():
    return RNNHead(nn.GRU(3, 4), nn.Linear(4, 2))


@register("lstm_constant_h0", randn(2, 30, 3), time_dim=1, tags={"rnn"})
def lstm_constant_h0():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(3, 4, batch_first=True)
            self.register_buffer("h0", torch.randn(1, 2, 4))
            self.register_buffer("c0", torch.randn(1, 2, 4))

        def forward(self, x):
            y, _ = self.rnn(x, (self.h0, self.c0))
            return y
    return M()


@register("crnn", randn(2, 2, 64), tags={"rnn", "conv"})
def crnn():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv1d(2, 4, 5, stride=2, padding=2)
            self.c2 = nn.Conv1d(4, 4, 3, padding=1)
            self.bn = nn.BatchNorm1d(4)
            self.gru = nn.GRU(4, 6, num_layers=2, batch_first=True)
            self.fc = nn.Linear(6, 3)

        def forward(self, x):
            y = torch.relu(self.bn(self.c1(x)))
            y = torch.relu(self.c2(y)) + y
            y, _ = self.gru(y.transpose(1, 2))
            return self.fc(y).transpose(1, 2)
    return M()


@register("gru_after_valid_conv_warmup", randn(1, 2, 41), tags={"rnn", "conv"})
def gru_after_valid_conv_warmup():
    """conv without padding: the first hop-1 calls deliver 0 frames to the GRU."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv1d(2, 3, 5, stride=2)
            self.gru = nn.GRU(3, 2)

        def forward(self, x):
            y = self.c(x).permute(2, 0, 1)     # (T, B, C)
            y, _ = self.gru(y)
            return y
    return M()


@register("lstm_proj_residual", randn(2, 30, 4), time_dim=1, tags={"rnn", "sync"})
def lstm_proj_residual():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(4, 6, proj_size=4, batch_first=True)
            self.rnn2 = nn.GRU(4, 4, batch_first=True)

        def forward(self, x):
            y, _ = self.rnn(x)
            y = y + x
            z, _ = self.rnn2(y)
            return z + y
    return M()


@register("gru_then_conv_then_lstm", randn(1, 2, 50), tags={"rnn", "conv"})
def gru_then_conv_then_lstm():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(2, 4, batch_first=True)
            self.c = nn.Conv1d(4, 4, 3, padding=1)
            self.l = nn.LSTM(4, 2, batch_first=True)

        def forward(self, x):                      # (B, C, T)
            y, _ = self.g(x.transpose(1, 2))
            y = torch.tanh(self.c(y.transpose(1, 2)))
            y, _ = self.l(y.transpose(1, 2))
            return y.transpose(1, 2)
    return M()
