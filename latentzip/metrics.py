"""Rate and distortion metrics."""

import math

import bjontegaard
import numpy as np
import torch
from pytorch_msssim import ms_ssim as _ms_ssim


def bpp(num_bytes: int, height: int, width: int) -> float:
    """Bits per pixel of an encoded file (pixels, not pixels x channels: raw RGB = 24)."""
    return num_bytes * 8 / (height * width)


def psnr(x: torch.Tensor, y: torch.Tensor) -> float:
    """PSNR in dB over all RGB values, for tensors in [0, 1]. Identical images give inf."""
    mse = torch.mean((x.double() - y.double()) ** 2).item()  # float64: float32 sums drift at 40+ dB
    return math.inf if mse == 0 else -10 * math.log10(mse)


def ms_ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    """MS-SSIM for (N, 3, H, W) tensors in [0, 1]; each side must exceed 160 px."""
    return _ms_ssim(x, y, data_range=1.0).item()


def ms_ssim_db(value):
    """MS-SSIM on a decibel scale, -10 log10(1 - value): spreads out the crowded values near 1."""
    return -10 * np.log10(1 - np.asarray(value))


def bd_rate(rate_anchor, dist_anchor, rate_test, dist_test) -> float:
    """Bjontegaard-delta rate in percent (cubic fit). Negative: test needs fewer bits.

    dist is PSNR or ms_ssim_db. The two curves may have different numbers of points.
    """
    return bjontegaard.bd_rate(rate_anchor, dist_anchor, rate_test, dist_test, method="cubic",
                               require_matching_points=False, min_overlap=0)
