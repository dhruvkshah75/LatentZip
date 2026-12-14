import math

import numpy as np
import torch

from latentzip.metrics import bd_rate, bpp, ms_ssim, psnr


def test_bpp_raw_rgb_is_24():
    assert bpp(768 * 512 * 3, 512, 768) == 24.0


def test_psnr_known_values():
    a = torch.rand(1, 3, 32, 48)
    assert psnr(a, a) == math.inf
    # constant error 0.1 -> MSE 0.01 -> 20 dB (float64: float32 0.1 is not exactly 0.1)
    assert abs(psnr(torch.zeros(1, 3, 8, 8), torch.full((1, 3, 8, 8), 0.1, dtype=torch.float64)) - 20.0) < 1e-9


def test_ms_ssim_identical_and_noisy():
    torch.manual_seed(0)
    a = torch.rand(1, 3, 192, 256)  # each side must exceed 160 px for 5 scales
    assert abs(ms_ssim(a, a) - 1.0) < 1e-6
    assert ms_ssim(a, (a + 0.1 * torch.randn_like(a)).clamp(0, 1)) < 0.99


def test_bd_rate_sign():
    rate = np.array([0.25, 0.5, 1.0, 2.0])
    dist = np.array([28.0, 31.0, 34.0, 37.0])
    assert abs(bd_rate(rate, dist, rate, dist)) < 1e-6
    # same quality at 80% of the bits -> -20%
    assert abs(bd_rate(rate, dist, 0.8 * rate, dist) - (-20.0)) < 1e-6
