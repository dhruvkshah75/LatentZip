"""Entropy model: gives every integer in the latent a probability, and so a cost in bits.

Factorized density (Balle et al. 2018, appendix 6.1). Each channel has its own learned
cumulative distribution function (CDF), shared by every position in that channel, and
channels and positions are treated as independent. The probability of the integer k is
the probability mass between k - 1/2 and k + 1/2:

    p(k) = CDF(k + 1/2) - CDF(k - 1/2)        bits = -log2 p(k)

The CDF of each channel is a tiny network, 1 -> 3 -> 3 -> 3 -> 3 -> 1, built so it can
only rise from 0 to 1:
- the matrices H are passed through softplus, so every weight is positive;
- each hidden layer adds tanh(a) * tanh(x), and |tanh(a)| < 1 keeps that rising;
- the last layer ends in a sigmoid, which maps any number into (0, 1).

In training, uniform noise in [-1/2, 1/2) stands in for rounding, so the bit cost stays
smooth. In eval mode the values are rounded for real.
"""

import torch
import torch.nn.functional as F
from torch import nn

LIKELIHOOD_MIN = 1e-9  # caps one value's cost at about 30 bits, and keeps log2 away from log2(0)


class FactorizedDensity(nn.Module):
    """One learned CDF per channel. forward(y) -> (y_hat, likelihoods), both shaped like y."""

    def __init__(self, channels: int, filters=(3, 3, 3, 3), init_scale: float = 10.0):
        super().__init__()
        dims = (1, *filters, 1)
        scale = init_scale ** (1 / (len(filters) + 1))
        self.H, self.b, self.a = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
        for i in range(len(filters) + 1):
            # chosen so the starting CDF spreads over roughly [-init_scale, init_scale]
            h = torch.log(torch.expm1(torch.tensor(1 / scale / dims[i + 1])))
            self.H.append(nn.Parameter(torch.full((channels, dims[i + 1], dims[i]), h.item())))
            self.b.append(nn.Parameter(torch.rand(channels, dims[i + 1], 1) - 0.5))
            if i < len(filters):
                self.a.append(nn.Parameter(torch.zeros(channels, dims[i + 1], 1)))

    def logits(self, v: torch.Tensor) -> torch.Tensor:
        """CDF before its final sigmoid, for v shaped (C, 1, n): one row of values per channel."""
        for i, (H, b) in enumerate(zip(self.H, self.b)):
            v = torch.matmul(F.softplus(H), v) + b
            if i < len(self.a):
                v = v + torch.tanh(self.a[i]) * torch.tanh(v)
        return v

    def likelihood(self, y_hat: torch.Tensor) -> torch.Tensor:
        """p(y_hat) = CDF(y_hat + 1/2) - CDF(y_hat - 1/2), elementwise. y_hat is (B, C, H, W)."""
        c = y_hat.shape[1]
        v = y_hat.transpose(0, 1).reshape(c, 1, -1)  # every value of channel c in one row
        lower, upper = self.logits(v - 0.5), self.logits(v + 0.5)
        # in the right tail both CDFs are ~1 and their difference rounds to 0 in float32;
        # mirroring there (1 - CDF) gives the same mass from two small, precise numbers
        sign = -torch.sign(lower + upper).detach()
        p = torch.abs(torch.sigmoid(sign * upper) - torch.sigmoid(sign * lower))
        p = p.reshape(c, y_hat.shape[0], *y_hat.shape[2:]).transpose(0, 1)
        # floor the value, but keep the gradient, so the rate can still pull far-off values back in
        return p + (p.clamp_min(LIKELIHOOD_MIN) - p).detach()

    @torch.autocast("cuda", enabled=False)  # float16 would round tiny likelihoods to 0: bits must be float32
    def forward(self, y: torch.Tensor):
        y = y.float()
        if self.training:
            y_hat = y + torch.empty_like(y).uniform_(-0.5, 0.5)
        else:
            y_hat = torch.round(y)
        return y_hat, self.likelihood(y_hat)
