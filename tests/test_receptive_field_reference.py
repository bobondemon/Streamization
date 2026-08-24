"""Cross-check the receptive-field arithmetic against an external reference implementation.

google-research/receptive_field (the official code of Araujo et al., Distill 2019, formerly
`tf.contrib.receptive_field`) publishes the receptive field / effective stride / effective padding
of a set of TF-slim backbones.  `model_zoo/rf_backbones.py` ports those backbones to PyTorch;
here we check that streamization computes exactly the same three numbers.

The streaming equivalence of the same models is covered by `tests/test_model_zoo.py`, since they
are registered in the zoo.
"""
import pytest
import torch
import torch.fx as fx

from helpers import classify
from model_zoo import by_name
from model_zoo.rf_backbones import RF_REFERENCE, TIME_DIM
from streamization import streamize
from streamization.analysis import analyze


def _analyze(name):
    entry = by_name(name)
    gm, infos = classify(entry.build(), entry.example_input(), time_dim=TIME_DIM)
    return analyze(gm, infos, time_dim=TIME_DIM)


@pytest.mark.parametrize("name,expected", sorted(RF_REFERENCE.items()))
def test_matches_google_receptive_field_table(name, expected):
    """(receptive field, effective stride, effective padding) must match the published table exactly."""
    out = _analyze(name).output_infos[0]
    assert (int(out.rf), out.S, -out.a) == expected


@pytest.mark.parametrize("name", sorted(RF_REFERENCE))
def test_offsets_are_consistent_with_the_table(name):
    """`a`/`b` are the interval the table describes: output j reads input [j*S - pad, ... + rf - 1]."""
    rf, stride, pad = RF_REFERENCE[name]
    out = _analyze(name).output_infos[0]
    assert out.a == -pad
    assert out.b == -pad + rf - 1
    assert out.lookahead == float(out.b)


def test_report_exposes_the_reference_quantities():
    """`Report.receptive_field / effective_stride / effective_padding` use the reference vocabulary."""
    name = "alexnet_v2"
    entry = by_name(name)
    res = streamize(fx.symbolic_trace(entry.build()), entry.example_input(), time_dim=TIME_DIM)
    rep = res.analysis
    assert (int(rep.receptive_field), rep.effective_stride, rep.effective_padding) == RF_REFERENCE[name]


def test_empirical_receptive_field_of_a_ported_backbone():
    """Autograd cross-check: the input rows an output row actually depends on match [a, b]."""
    entry = by_name("resnet_v1_50")
    model = entry.build()
    an = _analyze("resnet_v1_50")
    out = an.output_infos[0]
    S, a, b = int(out.S), int(out.a), int(out.b)

    # long enough that some output row has its whole receptive field inside the input
    H = 2 * (b - a + 1) + 4 * S
    x = torch.randn(1, 3, H, 8, requires_grad=True)
    y = model(x)
    j = y.shape[TIME_DIM] // 2
    y[:, :, j].abs().sum().backward()
    rows = (x.grad.abs().sum(dim=(0, 1, 3)) > 0).nonzero().flatten().tolist()
    assert (min(rows), max(rows)) == (j * S + a, j * S + b)
