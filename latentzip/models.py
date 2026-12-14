"""The codec's two main networks: g_a (encoder) and g_s (decoder).

    x (3, H, W) --g_a--> y (M, H/16, W/16) --round--> y_hat --g_s--> x_hat (3, H, W)

y is rounded because the file can only store integers. Sizes follow the roadmap's
"How it works" tab: N = 128, M = 192, four 5x5 stride-2 layers in each network.
Inputs are padded to a multiple of 64 and the output is cropped back.

`Autoencoder` trains on reconstruction error only; the rate term comes later.
"""

import torch
import torch.nn.functional as F
from torch import nn

N, M = 128, 192  # channels inside g_a / g_s, channels of the latent y


def conv(cin: int, cout: int) -> nn.Conv2d:
    """5x5 conv, stride 2: halves height and width."""
    return nn.Conv2d(cin, cout, 5, stride=2, padding=2)


def deconv(cin: int, cout: int) -> nn.ConvTranspose2d:
    """5x5 transposed conv, stride 2: doubles height and width (output_padding gives 64, not 63)."""
    return nn.ConvTranspose2d(cin, cout, 5, stride=2, padding=2, output_padding=1)


def analysis_transform(n: int = N, m: int = M) -> nn.Sequential:
    """g_a: image (B, 3, H, W) -> latent y (B, m, H/16, W/16). No activation at the end."""
    # shortcut: ReLU stands in for GDN, swap in latentzip.layers.GDN once it exists
    return nn.Sequential(conv(3, n), nn.ReLU(), conv(n, n), nn.ReLU(), conv(n, n), nn.ReLU(), conv(n, m))


def synthesis_transform(n: int = N, m: int = M) -> nn.Sequential:
    """g_s: y_hat (B, m, h, w) -> image (B, 3, 16h, 16w). Output is not clamped to [0, 1]."""
    # shortcut: ReLU stands in for IGDN, swap in latentzip.layers.IGDN once it exists
    return nn.Sequential(deconv(m, n), nn.ReLU(), deconv(n, n), nn.ReLU(), deconv(n, n), nn.ReLU(), deconv(n, 3))


def round_ste(y: torch.Tensor) -> torch.Tensor:
    """Round forward; pass the gradient through unchanged backward.

    Plain rounding has zero gradient almost everywhere, so g_a could not learn.
    """
    return y + (torch.round(y) - y).detach()


def pad_to(x: torch.Tensor, multiple: int = 64) -> torch.Tensor:
    """Pad bottom and right to a multiple of `multiple` by repeating edge pixels."""
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % multiple, 0, -h % multiple), mode="replicate")


class Autoencoder(nn.Module):
    """x -> pad -> g_a -> round -> g_s -> crop -> x_hat, rounding in training too.

    forward(x) takes (B, 3, H, W) in [0, 1], any size, and returns
    {"x_hat": same shape as x, unclamped; "y_hat": the rounded latent}.
    """

    def __init__(self, n: int = N, m: int = M):
        super().__init__()
        self.g_a = analysis_transform(n, m)
        self.g_s = synthesis_transform(n, m)

    def forward(self, x: torch.Tensor) -> dict:
        h, w = x.shape[-2:]
        y = self.g_a(pad_to(x))
        y_hat = round_ste(y)
        x_hat = self.g_s(y_hat)[..., :h, :w]  # crop the padding back off
        return {"x_hat": x_hat, "y_hat": y_hat}
