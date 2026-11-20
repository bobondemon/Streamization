"""Pre-trained GTCRN (ICASSP 2024): adapter == the official model, streaming == offline == the authors' own streaming model."""
import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from conftest import assert_streams_equal
from model_zoo import ZooUnavailable
from model_zoo.pretrained_gtcrn import SFE, import_upstream, load_gtcrn, load_state_dict, stft
from streamization import streamize

pytestmark = [pytest.mark.slow, pytest.mark.network]   # the GTCRN code and checkpoints are downloaded on first use


def test_sfe_conv_matches_unfold():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 5, 33)
    unfold = nn.Unfold(kernel_size=(1, 3), padding=(0, 1))
    ref = unfold(x).reshape(2, 8 * 3, 5, 33)
    assert torch.equal(SFE(8)(x), ref)


@pytest.fixture(scope="module")
def gtcrn():
    try:
        return load_gtcrn()
    except ZooUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def upstream(gtcrn):
    pytest.importorskip("einops")
    try:
        return {name: import_upstream(path, f"gtcrn_upstream_{name}")
                for name, path in (("offline", "gtcrn.py"), ("stream", "stream/gtcrn_stream.py"),
                                   ("convert", "stream/modules/convert.py"))}
    except ZooUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def spec():
    torch.manual_seed(0)
    return stft(0.1 * torch.randn(2, 12000))          # (2, 257, 47, 2)


def test_adapter_equals_original_forward(gtcrn, upstream, spec):
    orig = upstream["offline"].GTCRN().eval()
    orig.load_state_dict(load_state_dict())
    with torch.no_grad():
        assert torch.equal(orig(spec), gtcrn(spec))


def test_gtcrn_streams_exactly(gtcrn, spec):
    res, err = assert_streams_equal(gtcrn, spec, time_dim=2, hops=[1, 2, 5, spec.shape[2]], n_random=2)
    assert res.min_hop == 1
    assert res.analysis.lookahead == 0                # causal: every output frame is final when its input arrives
    assert err < 1e-12


def test_streaming_matches_authors_streaming_model(gtcrn, upstream, spec):
    """Frame by frame, the streamized graph and the hand-written StreamGTCRN (its conv / TRA / inter-RNN caches) agree."""
    orig = upstream["offline"].GTCRN().eval()
    orig.load_state_dict(load_state_dict())
    ref = upstream["stream"].StreamGTCRN().eval()
    upstream["convert"].convert_to_stream(ref, orig)
    x = spec[:1]
    with torch.no_grad():
        conv_cache, tra_cache, inter_cache = torch.zeros(2, 1, 16, 16, 33), torch.zeros(2, 3, 1, 1, 16), torch.zeros(2, 1, 33, 16)
        frames = []
        for i in range(x.shape[2]):
            y, conv_cache, tra_cache, inter_cache = ref(x[:, :, i:i + 1], conv_cache, tra_cache, inter_cache)
            frames.append(y)
        theirs = torch.cat(frames, dim=2)
        ours = streamize(fx.symbolic_trace(gtcrn), x, time_dim=2).runner().run(x, hop=1)
    assert torch.allclose(ours, theirs, atol=1e-5), (ours - theirs).abs().max()


@pytest.mark.parametrize("checkpoint", ["dns3", "vctk"])
def test_fold_batchnorms_is_exact(checkpoint, gtcrn):
    """Folding BatchNorm into the (grouped, transposed) convs -- what prepare_pt2e's own fusion gets wrong -- is exact."""
    import copy
    from model_zoo.pretrained_gtcrn import fold_batchnorms
    m = load_gtcrn(checkpoint).double()
    folded = fold_batchnorms(copy.deepcopy(m))
    assert not any(isinstance(k, nn.BatchNorm2d) for k in folded.modules())
    x = stft(0.1 * torch.randn(2, 8000, dtype=torch.float64))
    with torch.no_grad():
        assert torch.allclose(folded(x), m(x), atol=1e-12)


def test_exported_gtcrn_streams(gtcrn, spec):
    """The torch.export graph PT2E starts from: its GRUs keep a dynamic length (rnn_ops), and it streams exactly."""
    import copy
    from model_zoo.pretrained_gtcrn import fold_batchnorms
    from streamization import export_for_streaming
    m = fold_batchnorms(copy.deepcopy(gtcrn)).double()
    x = spec.double()
    gm = export_for_streaming(m, x, time_dim=2)
    res, err = assert_streams_equal(gm, x, time_dim=2, hops=[1, 5, x.shape[2]], n_random=1, gm=gm, dtype=None)
    assert res.min_hop == 1 and err < 1e-12
