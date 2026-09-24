"""TF-slim image backbones ported to PyTorch, used to validate the receptive-field arithmetic.

The reference is google-research/receptive_field (the official implementation of
Araujo et al., "Computing Receptive Fields of Convolutional Neural Networks", Distill 2019,
formerly `tf.contrib.receptive_field`), whose README publishes the receptive field / effective
stride / effective padding of a set of well-known backbones.  `RF_REFERENCE` below is that table;
`tests/test_receptive_field_reference.py` checks that streamization reproduces it exactly.

Correspondence of the two vocabularies (both describe the same interval, output j depends on
input `[j*S - padding, j*S - padding + rf - 1]`):

    receptive field   <->  NodeInfo.rf = b - a + 1   (Report.receptive_field)
    effective stride  <->  NodeInfo.S                (Report.effective_stride)
    effective padding <->  -a                        (Report.effective_padding)

streamization computes these along a single time axis; these backbones are symmetric in H and W,
so analysing the H axis (`time_dim=2` of an NCHW tensor) gives the reference numbers.

Two different "SAME" conventions have to be reproduced faithfully -- they do not change the
receptive field but they do change the effective padding:

  * TF `padding='SAME'` (alexnet / vgg / mobilenet): `pad_total = max(k - s, 0)`, split
    `pad_left = pad_total // 2`.  A 3x3 stride-2 layer therefore has `pad_left = 0`.
  * slim `resnet_utils.conv2d_same` (resnet_v1): `pad_total = k - 1` *regardless of stride*,
    split `pad_beg = pad_total // 2`, then a VALID convolution.  A 3x3 stride-2 layer has
    `pad_left = 1` and the 7x7 stride-2 stem has `pad_left = 3`.

`slim.max_pool2d` defaults to `padding='VALID'`, which is what alexnet / vgg / resnet use.

Receptive field, stride and padding do not depend on the number of channels, so every model is
built at 1/WIDTH_DIV of its real width to keep the streaming regression test cheap.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import randn, register

# google-research/receptive_field README table (https://github.com/google-research/receptive_field)
# name -> (receptive field, effective stride, effective padding)
RF_REFERENCE = {
    "alexnet_v2": (195, 32, 64),
    "vgg_16": (212, 32, 90),
    "mobilenet_v1": (315, 32, 126),
    "mobilenet_v1_075": (315, 32, 126),
    "resnet_v1_50": (483, 32, 239),
    "resnet_v1_101": (1027, 32, 511),
    "resnet_v1_152": (1507, 32, 751),
    "resnet_v1_200": (1763, 32, 879),
}

# example inputs, time axis = H (dim 2).  W only has to survive the network: TF SAME padding is
# derived for lengths that are multiples of the stride, so W is a multiple of the total stride.
EXAMPLE_INPUT = {
    "alexnet_v2": (1, 3, 224, 96),
    "vgg_16": (1, 3, 128, 32),
    "mobilenet_v1": (1, 3, 128, 32),
    "mobilenet_v1_075": (1, 3, 128, 32),
    "resnet_v1_50": (1, 3, 128, 8),
    "resnet_v1_101": (1, 3, 128, 8),
    "resnet_v1_152": (1, 3, 128, 8),
    "resnet_v1_200": (1, 3, 128, 8),
}

WIDTH_DIV = 16          # channels are scaled down; the RF numbers do not depend on them
TIME_DIM = 2            # NCHW -> H


def _w(c: int, mult: float = 1.0) -> int:
    return max(1, int(round(c * mult)) // WIDTH_DIV)


def same_pad(k: int, s: int):
    """TF 'SAME' padding for an input length that is a multiple of the stride."""
    total = max(k - s, 0)
    return total // 2, total - total // 2


def _pad4(kh, kw, sh, sw):
    """F.pad argument order is (left, right, top, bottom) = (W, W, H, H)."""
    top, bottom = same_pad(kh, sh)
    left, right = same_pad(kw, sw)
    return left, right, top, bottom


class SameConv2d(nn.Module):
    """TF `slim.conv2d(..., padding='SAME')`: explicit (possibly asymmetric) zero padding + VALID conv."""

    def __init__(self, ci, co, k, stride=1, groups=1, bn=False, relu=True):
        super().__init__()
        kh, kw = (k, k) if isinstance(k, int) else k
        sh = sw = stride
        self.pad = _pad4(kh, kw, sh, sw)
        self.conv = nn.Conv2d(ci, co, (kh, kw), stride=stride, groups=groups, bias=not bn)
        self.norm = nn.BatchNorm2d(co) if bn else None
        self.relu = relu

    def forward(self, x):
        x = self.conv(F.pad(x, self.pad))
        if self.norm is not None:
            x = self.norm(x)
        return F.relu(x) if self.relu else x


class Conv2dSame(nn.Module):
    """slim `resnet_utils.conv2d_same`: pad_total = k - 1 (independent of the stride), then VALID."""

    def __init__(self, ci, co, k, stride=1, bn=True, relu=True):
        super().__init__()
        total = k - 1
        beg = total // 2
        self.pad = (beg, total - beg, beg, total - beg)
        self.conv = nn.Conv2d(ci, co, k, stride=stride, bias=not bn)
        self.norm = nn.BatchNorm2d(co) if bn else None
        self.relu = relu

    def forward(self, x):
        x = self.conv(F.pad(x, self.pad))
        if self.norm is not None:
            x = self.norm(x)
        return F.relu(x) if self.relu else x


# ---------------------------------------------------------------------------------------
# alexnet_v2 / vgg_16  (slim: convs 'SAME', pools 'VALID', no normalizer)
# ---------------------------------------------------------------------------------------

def alexnet_v2():
    """slim alexnet_v2 up to the 'pool5' end point (the benchmark's last conv end point)."""
    c = [_w(64), _w(192), _w(384), _w(384), _w(256)]
    return nn.Sequential(
        nn.Conv2d(3, c[0], 11, stride=4), nn.ReLU(),         # conv1, VALID
        nn.MaxPool2d(3, 2),                                   # pool1, VALID
        SameConv2d(c[0], c[1], 5),                            # conv2, SAME
        nn.MaxPool2d(3, 2),                                   # pool2, VALID
        SameConv2d(c[1], c[2], 3),                            # conv3
        SameConv2d(c[2], c[3], 3),                            # conv4
        SameConv2d(c[3], c[4], 3),                            # conv5
        nn.MaxPool2d(3, 2),                                   # pool5, VALID
    )


def vgg_16():
    """slim vgg_16 up to the 'pool5' end point."""
    layers, ci = [], 3
    for co, n in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
        for _ in range(n):
            layers.append(SameConv2d(ci, _w(co), 3))
            ci = _w(co)
        layers.append(nn.MaxPool2d(2, 2))                     # VALID
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------------------
# mobilenet_v1  (slim: everything 'SAME', batch norm + relu after every conv)
# ---------------------------------------------------------------------------------------

_MOBILENET_DEFS = [  # (out channels, stride) of the 13 depthwise-separable blocks
    (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1),
    (512, 1), (512, 1), (512, 1), (512, 1), (1024, 2), (1024, 1),
]


class SeparableConv(nn.Module):
    """slim `separable_conv2d` (depth_multiplier=1, SAME) followed by a 1x1 pointwise conv."""

    def __init__(self, ci, co, stride):
        super().__init__()
        self.depthwise = SameConv2d(ci, ci, 3, stride=stride, groups=ci, bn=True)
        self.pointwise = SameConv2d(ci, co, 1, bn=True)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def mobilenet_v1(depth_multiplier=1.0):
    """slim mobilenet_v1 up to the 'Conv2d_13_pointwise' end point."""
    ci = _w(32, depth_multiplier)
    layers = [SameConv2d(3, ci, 3, stride=2, bn=True)]        # Conv2d_0
    for co, s in _MOBILENET_DEFS:
        co = _w(co, depth_multiplier)
        layers.append(SeparableConv(ci, co, s))
        ci = co
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------------------
# resnet_v1  (slim: conv2d_same everywhere, block stride carried by the *last* unit)
# ---------------------------------------------------------------------------------------

class Bottleneck(nn.Module):
    """slim `resnet_v1.bottleneck`: 1x1 -> conv2d_same 3x3 (stride) -> 1x1, plus the shortcut."""

    def __init__(self, ci, base, stride):
        super().__init__()
        depth = base * 4
        self.conv1 = SameConv2d(ci, base, 1, bn=True)
        self.conv2 = Conv2dSame(base, base, 3, stride=stride)
        self.conv3 = SameConv2d(base, depth, 1, bn=True, relu=False)
        if ci == depth:
            # slim's subsample() is max_pool2d([1, 1], stride); a strided slice would be rejected
            # by streamization and is anyway the same window (k=1, s=stride, no padding).
            self.shortcut = nn.MaxPool2d(1, stride=stride) if stride > 1 else nn.Identity()
        else:
            self.shortcut = SameConv2d(ci, depth, 1, stride=stride, bn=True, relu=False)

    def forward(self, x):
        return F.relu(self.shortcut(x) + self.conv3(self.conv2(self.conv1(x))))


def resnet_v1(units):
    """slim resnet_v1 up to the 'block4' end point (include_root_block=True, global_pool=False)."""
    ci = _w(64)
    layers = [Conv2dSame(3, ci, 7, stride=2), nn.MaxPool2d(3, 2)]   # conv1 + pool1 (VALID)
    for base, n, block_stride in zip([64, 128, 256, 512], units, [2, 2, 2, 1]):
        base = _w(base)
        for i in range(n):
            layers.append(Bottleneck(ci, base, block_stride if i == n - 1 else 1))
            ci = base * 4
    return nn.Sequential(*layers)


_RESNET_UNITS = {"resnet_v1_50": [3, 4, 6, 3], "resnet_v1_101": [3, 4, 23, 3],
                 "resnet_v1_152": [3, 8, 36, 3], "resnet_v1_200": [3, 24, 36, 3]}

BUILDERS = {
    "alexnet_v2": alexnet_v2,
    "vgg_16": vgg_16,
    "mobilenet_v1": lambda: mobilenet_v1(1.0),
    "mobilenet_v1_075": lambda: mobilenet_v1(0.75),
    **{name: (lambda u=u: resnet_v1(u)) for name, u in _RESNET_UNITS.items()},
}


# ---------------------------------------------------------------------------------------
# zoo registration: every model also gets the streaming-equivalence check of test_model_zoo
# ---------------------------------------------------------------------------------------

def calibrate_bn(model: nn.Module, shape) -> nn.Module:
    """Rescale every BatchNorm from one pass over a fixed random input, so its output has unit RMS.

    Freshly built, BN is the identity and PyTorch's default conv init shrinks the variance ~6x per
    conv+relu: mobilenet_v1's 27 layers end at ~1e-12, below any allclose atol, which makes the
    streaming check vacuous. Variance-preserving init (kaiming) fixes the plain stacks but doubles
    the variance per residual block in resnet_v1_200; calibrated BN keeps every model near O(1).

    Only a per-layer scale is calibrated (every running_var = the layer's E[x^2], running_mean
    stays 0). Centering as well would silence about half of the relus and cut the edge rows of
    the receptive field out of the graph, hiding exactly the frames a streaming bug is most likely
    to get wrong; per-channel scales would blow near-dead channels up by up to 1/sqrt(eps), and
    mobilenet's output would peak at ~1e4 with float32 noise to match.
    """
    def set_scale(bn, inp):
        bn.running_var.fill_(inp[0].pow(2).mean().item())

    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    hooks = [bn.register_forward_pre_hook(set_scale) for bn in bns]   # eval pass: each layer sees the calibrated ones before it
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))   # leaves the global RNG alone
    with torch.no_grad():
        model.eval()(x)
    for h in hooks:
        h.remove()
    return model


def _register_all():
    for name, build in BUILDERS.items():
        # min_hop is 32 for all of them (effective stride 32); pin the hops to keep the test cheap
        register(name, randn(*EXAMPLE_INPUT[name]), time_dim=TIME_DIM,
                 tags={"rf2d", "conv", "image"}, hops=[32, 64])(
            lambda build=build, shape=EXAMPLE_INPUT[name]: calibrate_bn(build(), shape))


_register_all()
