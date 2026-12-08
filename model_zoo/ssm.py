"""State-space models: the Mamba block (`streamization.Mamba`, a selective scan on `gated_scan`), on its own and as the
narrow-band block of online SpatialNet."""
import torch.nn as nn

from streamization import Mamba

from . import randn, register


@register("mamba_causal", randn(2, 40, 8), time_dim=1, tags={"ssm"})
def mamba_causal():
    """Two Mamba blocks with pre-norm residuals: the decay of every channel and state changes per frame, an infinite
    receptive field in a fixed state (one frame of h per block, and the d_conv - 1 frames of its short conv)."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.norms = nn.ModuleList([nn.LayerNorm(8), nn.LayerNorm(8)])
            self.blocks = nn.ModuleList([Mamba(8, d_state=4, d_conv=4), Mamba(8, d_state=4, d_conv=2)])

        def forward(self, x):
            for norm, block in zip(self.norms, self.blocks):
                x = x + block(norm(x))
            return x
    return M()


@register("mamba_narrowband", randn(2, 5, 30, 8), time_dim=2, tags={"ssm", "speech"})
def mamba_narrowband():
    """The narrow-band block of online SpatialNet with Mamba (oSpatialNet-Mamba, `mamba(16,4)` scaled down): (B, F, T, H)
    with frequency folded into the batch, one Mamba over time in place of the self-attention and another in place of the
    T-ConvFFN, each after a LayerNorm and with a residual."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_mhsa, self.norm_ffn = nn.LayerNorm(8), nn.LayerNorm(8)
            self.mhsa = Mamba(8, d_state=4, d_conv=4, layer_idx=0)
            self.tconvffn = Mamba(8, d_state=4, d_conv=4, layer_idx=0)

        def forward(self, x):                                      # (B, F, T, H)
            B, Fq, T, H = x.shape
            x = x + self.mhsa(self.norm_mhsa(x).reshape(B * Fq, T, H)).reshape(B, Fq, T, H)
            return x + self.tconvffn(self.norm_ffn(x).reshape(B * Fq, T, H)).reshape(B, Fq, T, H)
    return M()
