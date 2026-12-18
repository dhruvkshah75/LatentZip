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


SCALE_MIN = 0.11  # smallest sigma: below it nearly all mass is on one integer and the gradient vanishes
SCALE_TABLE = torch.exp(torch.linspace(torch.log(torch.tensor(SCALE_MIN)), torch.log(torch.tensor(256.0)), 64))


class LowerBound(torch.autograd.Function):
    """max(x, bound). Backward lets the gradient through when it would raise x, so x can leave the floor."""

    @staticmethod
    def forward(ctx, x, bound):
        ctx.save_for_backward(x)
        ctx.bound = bound
        return x.clamp_min(bound)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * ((x >= ctx.bound) | (grad < 0)), None


class GaussianConditional(nn.Module):
    """Every value of y gets its own Gaussian N(mean, scale), predicted by the hyperprior.

        p(k) = Phi((k - mean + 1/2) / scale) - Phi((k - mean - 1/2) / scale)

    forward(y, scales, means) -> (y_hat, likelihoods), all shaped like y. y_hat is y plus noise
    in training and round(y - mean) + mean in eval: what the file stores is the integer y - mean.
    """

    @staticmethod
    def likelihood(y_hat, scales, means):
        scales = LowerBound.apply(scales, SCALE_MIN)
        v = (y_hat - means).abs()  # symmetric: work in the left tail, where float32 keeps small masses
        cdf = lambda t: 0.5 * torch.erfc(-t / 2**0.5)
        p = cdf((0.5 - v) / scales) - cdf((-0.5 - v) / scales)
        return p + (p.clamp_min(LIKELIHOOD_MIN) - p).detach()

    @torch.autocast("cuda", enabled=False)
    def forward(self, y, scales, means):
        y, scales, means = y.float(), scales.float(), means.float()
        if self.training:
            y_hat = y + torch.empty_like(y).uniform_(-0.5, 0.5)
        else:
            y_hat = torch.round(y - means) + means
        return y_hat, self.likelihood(y_hat, scales, means)


def scale_index(scales: torch.Tensor) -> torch.Tensor:
    """Which of the 64 coding tables each sigma uses: the smallest table entry >= sigma (Day 10's coder)."""
    return torch.bucketize(scales, SCALE_TABLE).clamp_max(len(SCALE_TABLE) - 1)


TAIL_MASS = 1e-9  # chance a value falls outside its table and needs the escape slot


def gaussian_tables(precision: int = 16) -> tuple[list[list[int]], list[int]]:
    """Integer CDF tables for the range coder: one per SCALE_TABLE sigma, for k = round(y - mean).

    Table i covers k = -r .. r, with r = ceil(sigma * 6.1) (all but TAIL_MASS of N(0, sigma)), plus one
    escape slot for anything outside. Counts add up to 2^precision and every slot has at least 1, so
    any value can be coded. Returns (cdfs, offsets): cdfs[i] has len(slots) + 1 entries, from 0 up to
    2^precision; offsets[i] = -r is the value of slot 0. Built in float64 from fixed numbers, so the
    integers are the same on every machine: encoder and decoder must use identical tables.
    """
    total = 1 << precision
    z = -torch.special.ndtri(torch.tensor(TAIL_MASS / 2, dtype=torch.float64))
    cdfs, offsets = [], []
    for s in SCALE_TABLE.double():
        r = int(torch.ceil(s * z))
        k = torch.arange(-r, r + 1, dtype=torch.float64)
        p = torch.special.ndtr((k + 0.5) / s) - torch.special.ndtr((k - 0.5) / s)
        pmf = torch.cat([p, (1 - p.sum()).clamp_min(0).view(1)])  # last slot: escape
        counts = 1 + torch.round(pmf * (total - len(pmf))).long()  # 1 each, the rest shared out by probability
        counts[counts.argmax()] += total - counts.sum()  # rounding leftovers to the most likely value (k = 0)
        assert counts.min() >= 1 and counts.sum() == total
        cdfs.append([0] + torch.cumsum(counts, 0).tolist())
        offsets.append(-r)
    return cdfs, offsets
