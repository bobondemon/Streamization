"""Pre-trained Demucs dns48: adapter == original model, and streaming == offline."""
import pytest
import torch

from conftest import assert_streams_equal
from model_zoo import ZooUnavailable
from model_zoo.pretrained_demucs import DNS48_PERIOD, SincDownsample2, SincUpsample2, load_dns48, valid_length

pytestmark = [pytest.mark.slow, pytest.mark.network]   # the dns48 weights (71 MB) are downloaded on first use

denoiser = pytest.importorskip("denoiser")


def test_conv_resample_matches_denoiser():
    from denoiser.resample import downsample2, upsample2
    torch.manual_seed(0)
    x = torch.randn(2, 1, 1000)
    assert torch.allclose(SincUpsample2()(x), upsample2(x), atol=1e-5)
    assert torch.allclose(SincDownsample2()(x), downsample2(x), atol=1e-5)


@pytest.fixture(scope="module")
def dns48():
    try:
        return load_dns48()
    except ZooUnavailable as e:
        pytest.skip(str(e))


def test_adapter_equals_original_forward(dns48):
    from denoiser import pretrained
    orig = pretrained.dns48().eval()
    torch.manual_seed(0)
    x = torch.randn(1, 1, valid_length(3000))
    with torch.no_grad():
        ref = orig(x)
        xn, std = dns48.normalise(x)
        out = std * dns48(xn)
    assert torch.allclose(ref, out, atol=1e-4), (ref - out).abs().max()


def test_dns48_streams_exactly(dns48):
    torch.manual_seed(0)
    x = torch.randn(1, 1, valid_length(1500))
    res, err = assert_streams_equal(dns48, x, hops=[DNS48_PERIOD, 3 * DNS48_PERIOD, x.shape[-1]], length_step=DNS48_PERIOD,
                                    n_random=1, atol=1e-4)
    assert res.min_hop == DNS48_PERIOD
    assert err < 1e-4
