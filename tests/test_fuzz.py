"""Random chains / DAGs of supported ops, random chunkings."""
import random

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from conftest import assert_streams_equal


class Branch(nn.Module):
    """x + f(x) where f keeps length and rate (odd kernel, symmetric padding)."""

    def __init__(self, c, k, d):
        super().__init__()
        self.f = nn.Conv1d(c, c, k, padding=(k - 1) * d // 2, dilation=d)

    def forward(self, x):
        return x + torch.relu(self.f(x))


class Causal(nn.Module):
    def __init__(self, c, k, d):
        super().__init__()
        self.k, self.d = k, d
        self.f = nn.Conv1d(c, c, k, dilation=d)

    def forward(self, x):
        return self.f(F.pad(x, ((self.k - 1) * self.d, 0)))


class Crop(nn.Module):
    def __init__(self, head, tail):
        super().__init__()
        self.head, self.tail = head, tail

    def forward(self, x):
        if self.head:
            x = x[..., self.head:]
        if self.tail:
            x = x[..., : -self.tail]
        return x


class GRUWrap(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g = nn.GRU(c, c, batch_first=True)

    def forward(self, x):
        y, _ = self.g(x.transpose(1, 2))
        return y.transpose(1, 2)


def random_model(rng: random.Random, c: int = 3, depth: int = 6):
    mods = []
    S = 1                      # cumulative stride (input frames per frame)
    for _ in range(depth):
        kind = rng.choice(["conv", "conv", "pool", "branch", "causal", "crop", "act", "convt", "up", "gru"])
        if kind == "conv":
            k = rng.randint(1, 6)
            s = rng.choice([1, 1, 2, 3]) if S <= 8 else 1
            p = rng.randint(0, k)
            d = rng.choice([1, 1, 2])
            mods.append(nn.Conv1d(c, c, k, stride=s, padding=p, dilation=d))
            S *= s
        elif kind == "pool":
            k = rng.randint(2, 4)
            s = rng.choice([1, 2]) if S <= 8 else 1
            p = rng.randint(0, k // 2)
            mods.append(rng.choice([nn.MaxPool1d, nn.AvgPool1d])(k, stride=s, padding=p))
            S *= s
        elif kind == "branch":
            mods.append(Branch(c, rng.choice([3, 5, 7]), rng.choice([1, 2])))
        elif kind == "causal":
            mods.append(Causal(c, rng.randint(2, 4), rng.choice([1, 2, 4])))
        elif kind == "crop":
            mods.append(Crop(rng.randint(0, 3), rng.randint(0, 3)))
        elif kind == "act":
            mods.append(rng.choice([nn.ReLU(), nn.Tanh(), nn.GELU(), nn.BatchNorm1d(c), nn.PReLU()]))
        elif kind == "convt" and S >= 2:
            s = rng.choice([2, 3])
            k = rng.randint(1, 2 * s + 1)
            p = rng.randint(0, k)
            op = rng.randint(0, s - 1)
            mods.append(nn.ConvTranspose1d(c, c, k, stride=s, padding=p, output_padding=op))
            S = S / s
        elif kind == "up" and S >= 2:
            f = 2
            mods.append(nn.Upsample(scale_factor=f))
            S = S / f
        elif kind == "gru":
            mods.append(GRUWrap(c))
    return nn.Sequential(*mods)


@pytest.mark.parametrize("seed", range(24))
def test_random_models(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    for attempt in range(20):
        m = random_model(rng)
        x = torch.randn(1, 3, 120)
        try:
            with torch.no_grad():
                y = m.eval()(x)
            if y.shape[-1] < 2:
                continue
        except RuntimeError:
            continue
        break
    else:
        pytest.skip("no valid random model")
    res, err = assert_streams_equal(m, x, seed=seed)
    assert err < 1e-4
