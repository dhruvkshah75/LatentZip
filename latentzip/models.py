"""The codec's networks: g_a (encoder), g_s (decoder), and the models built from them.

    x (3, H, W) --g_a--> y (M, H/16, W/16) --round--> y_hat --g_s--> x_hat (3, H, W)

y is rounded because the file can only store integers. Sizes follow the roadmap's
"How it works" tab: N = 128, M = 192, four 5x5 stride-2 layers in each network.
Inputs are padded to a multiple of 64 and the output is cropped back.

- `Autoencoder`: rounds with a straight-through gradient; trained on reconstruction error only.
- `FactorizedPrior`: adds the entropy model between g_a and g_s, so the latent has a cost in
  bits and the model can be trained on rate + distortion.
- `MeanScaleHyperprior`: also sends a small side latent z that predicts a Gaussian per value of y.
"""

import torch
import torch.nn.functional as F
from torch import nn

from latentzip.entropy import FactorizedDensity, GaussianConditional
from latentzip.layers import GDN, IGDN

N, M = 128, 192  # channels inside g_a / g_s, channels of the latent y


def conv(cin: int, cout: int) -> nn.Conv2d:
    """5x5 conv, stride 2: halves height and width."""
    return nn.Conv2d(cin, cout, 5, stride=2, padding=2)


def deconv(cin: int, cout: int) -> nn.ConvTranspose2d:
    """5x5 transposed conv, stride 2: doubles height and width (output_padding gives 64, not 63)."""
    return nn.ConvTranspose2d(cin, cout, 5, stride=2, padding=2, output_padding=1)


def analysis_transform(n: int = N, m: int = M) -> nn.Sequential:
    """g_a: image (B, 3, H, W) -> latent y (B, m, H/16, W/16). No activation at the end."""
    return nn.Sequential(conv(3, n), GDN(n), conv(n, n), GDN(n), conv(n, n), GDN(n), conv(n, m))


def synthesis_transform(n: int = N, m: int = M) -> nn.Sequential:
    """g_s: y_hat (B, m, h, w) -> image (B, 3, 16h, 16w). Output is not clamped to [0, 1]."""
    return nn.Sequential(deconv(m, n), IGDN(n), deconv(n, n), IGDN(n), deconv(n, n), IGDN(n), deconv(n, 3))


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


class FactorizedPrior(nn.Module):
    """x -> pad -> g_a -> y -> entropy model -> y_hat -> g_s -> crop -> x_hat (Balle et al. 2018).

    The entropy model gives y_hat (y plus noise in training, rounded y in eval) and the
    probability of every value in it, from which the loss counts bits.

    forward(x) takes (B, 3, H, W) in [0, 1], any size, and returns
    {"x_hat": same shape as x, unclamped; "y_hat": the latent g_s decoded;
     "likelihoods": p(y_hat), same shape as y_hat}.
    """

    def __init__(self, n: int = N, m: int = M):
        super().__init__()
        self.g_a = analysis_transform(n, m)
        self.entropy = FactorizedDensity(m)
        self.g_s = synthesis_transform(n, m)

    def forward(self, x: torch.Tensor) -> dict:
        h, w = x.shape[-2:]
        y = self.g_a(pad_to(x))
        y_hat, likelihoods = self.entropy(y)
        x_hat = self.g_s(y_hat)[..., :h, :w]  # crop the padding back off
        return {"x_hat": x_hat, "y_hat": y_hat, "likelihoods": likelihoods}


class MeanScaleHyperprior(nn.Module):
    """FactorizedPrior plus a second, small autoencoder on y (Minnen et al. 2018, mean-scale, no context).

        y (M, H/16) --h_a--> z (N, H/64) --round--> z_hat --h_s--> scales, means (M, H/16 each)

    z_hat is stored first, with the factorized density. The decoder runs h_s on it to get a mean
    and scale for every value of y, and y is stored with those Gaussians: values the network can
    predict cost few bits. z is the "side information"; its density is the "hyperprior".

    forward(x) returns {"x_hat": same shape as x, "y_hat": what g_s decoded,
     "likelihoods": {"y": p(y_hat), "z": p(z_hat)}}.
    """

    def __init__(self, n: int = N, m: int = M):
        super().__init__()
        self.g_a = analysis_transform(n, m)
        self.g_s = synthesis_transform(n, m)
        self.h_a = nn.Sequential(nn.Conv2d(m, n, 3, padding=1), nn.LeakyReLU(), conv(n, n), nn.LeakyReLU(), conv(n, n))
        self.h_s = nn.Sequential(deconv(n, m), nn.LeakyReLU(), deconv(m, m * 3 // 2), nn.LeakyReLU(),
                                 nn.Conv2d(m * 3 // 2, 2 * m, 3, padding=1))
        self.entropy = FactorizedDensity(n)  # named like FactorizedPrior's, so the scripts' LR groups still work
        self.gaussian = GaussianConditional()

    def forward(self, x: torch.Tensor) -> dict:
        h, w = x.shape[-2:]
        y = self.g_a(pad_to(x))
        z_hat, z_likelihoods = self.entropy(self.h_a(y))
        scales, means = self.h_s(z_hat).chunk(2, dim=1)
        _, y_likelihoods = self.gaussian(y, scales, means)  # rate: noisy y in training
        y_hat = round_ste(y - means) + means  # g_s gets the rounded y a real decoder will have
        x_hat = self.g_s(y_hat)[..., :h, :w]
        return {"x_hat": x_hat, "y_hat": y_hat, "likelihoods": {"y": y_likelihoods, "z": z_likelihoods}}


MODELS = {"factorized": FactorizedPrior, "hyperprior": MeanScaleHyperprior}
