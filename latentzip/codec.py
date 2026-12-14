"""Lossless conversion between image files and (1, 3, H, W) tensors in [0, 1]."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_image(path: str | Path) -> torch.Tensor:
    """Read an image file as a float32 tensor of shape (1, 3, H, W) in [0, 1]."""
    with Image.open(path) as img:
        arr = np.array(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Turn a (1, 3, H, W) or (3, H, W) tensor in [0, 1] into an RGB image."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = (
        tensor.detach()
        .cpu()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()  # truncating instead of rounding is the classic off-by-one
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(arr, mode="RGB")
