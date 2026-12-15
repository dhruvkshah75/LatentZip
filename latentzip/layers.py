"""GDN and IGDN: the activations of g_a and g_s.

At every spot, GDN divides each channel by a learned measure of how strongly the
related channels fire there:

    y_i = x_i / sqrt(beta_i + sum_j gamma_ij * x_j^2)

This removes the strength (contrast) that channels share, so they are closer to
independent, which is what the factorized entropy model assumes. IGDN, used in the
decoder, multiplies by the same kind of term instead of dividing.

beta must stay > 0 and gamma >= 0, or the square root breaks. Training updates raw,
unconstrained numbers, and the layer squares them to get beta and gamma.
"""

import torch
import torch.nn.functional as F
from torch import nn

BETA_MIN = 1e-6  # keeps the divisor away from 0
PEDESTAL = 1e-6  # gamma's "zero": its raw value sqrt(1e-6) has a non-zero gradient, so it can still learn


class GDN(nn.Module):
    """Generalized divisive normalization over channels. (B, C, H, W) -> same shape."""

    inverse = False

    def __init__(self, channels: int, gamma_init: float = 0.1):
        super().__init__()
        self.beta_raw = nn.Parameter(torch.ones(channels))  # beta starts at 1 + BETA_MIN
        gamma = gamma_init * torch.eye(channels) + PEDESTAL  # each channel starts divided by itself only
        self.gamma_raw = nn.Parameter(gamma.sqrt())

    @property
    def beta(self) -> torch.Tensor:
        return self.beta_raw**2 + BETA_MIN

    @property
    def gamma(self) -> torch.Tensor:
        return self.gamma_raw**2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        # float32 even under AMP: x^2 overflows float16 (max 65504) once |x| > 256
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            # a 1x1 conv computes beta_i + sum_j gamma_ij * x_j^2 at every spot at once
            norm = F.conv2d(x * x, self.gamma.view(c, c, 1, 1), self.beta)
            return x * torch.sqrt(norm) if self.inverse else x * torch.rsqrt(norm)


class IGDN(GDN):
    """Inverse GDN for the decoder: x_i * sqrt(beta_i + sum_j gamma_ij * x_j^2)."""

    inverse = True
