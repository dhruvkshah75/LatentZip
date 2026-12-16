"""Rate-distortion loss: one number that trades file size against image quality.

    loss = R + lambda * 255^2 * D

- R (rate) is the estimated file size in bits per pixel: the bits of every latent value,
  -log2(likelihood), summed and divided by the number of pixels (B * H * W, not x 3).
- D (distortion) is the mean squared error between x and x_hat, for images in [0, 1].
- lambda is the quality knob: larger means sharper images and bigger files.

D is scaled by 255^2, as if pixels were 0-255. This is CompressAI's convention, so the
roadmap's lambda values (0.0067, 0.013, 0.025, ...) mean the same as in published results.
"""

import torch
from torch import nn


class RateDistortionLoss(nn.Module):
    def __init__(self, lmbda: float = 0.013):
        super().__init__()
        self.lmbda = lmbda

    def forward(self, out: dict, x: torch.Tensor) -> dict:
        """out is a model's output dict; x is the input batch (B, 3, H, W).

        out["likelihoods"] is one tensor, or a dict of them (hyperprior: y and z); all their bits count.
        """
        b, _, h, w = x.shape
        ls = out["likelihoods"]
        bpp = sum(-torch.log2(l).sum() for l in (ls.values() if isinstance(ls, dict) else [ls])) / (b * h * w)
        mse = torch.mean((out["x_hat"] - x) ** 2)
        return {"loss": bpp + self.lmbda * 255**2 * mse, "bpp": bpp, "mse": mse}
