import torch
import streamization as sz
from model_zoo import ZOO


def test_imports():
    assert sz.Kind.WINDOW.value == "window"
    spec = sz.TemporalSpec(sz.Kind.WINDOW, time_dim=2, k_eff=1, s=2)
    assert spec.k_fwd == 2
    st = sz.StateSpec("s0", "c", "fifo", 2, (1, 4, "T"), torch.float32, init_frames=2, steady_frames=2,
                      max_frames=2, frame_numel=4)
    assert st.bytes_steady == 2 * 4 * 4
    assert st.concrete_shape(3) == (1, 4, 3)


def test_errors_name_node():
    with_err = sz.UnsupportedOpError("conv_1", "bad")
    assert "conv_1" in str(with_err)
    assert isinstance(ZOO, list)
