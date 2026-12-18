"""Find the released weights of a quality level, downloading them the first time.

A weights file latentzip_q{N}.pt (made by scripts/export_weights.py) is a dict:
    format_version, quality, lmbda, config (MeanScaleHyperprior's arguments), model (float32 state dict),
    z_tables (cdfs, offsets: the integer tables for z, so that encoder and decoder share the same ones)
"""

import sys
import urllib.error
import urllib.request
from pathlib import Path

import torch

QUALITIES = (1, 2, 3, 4)
FORMAT_VERSION = 1
CACHE = Path.home() / ".cache" / "latentzip"
URL = "https://github.com/dhruvkshah75/LatentZip/releases/download/v0.1.0/{name}"


def find_weights(quality: int) -> Path | None:
    """Look in checkpoints/ and release/ (here, then in the repository), then in ~/.cache/latentzip/."""
    name = f"latentzip_q{quality}.pt"
    repo = Path(__file__).resolve().parents[1]
    folders = [root / sub for root in (Path.cwd(), repo) for sub in ("checkpoints", "release")]
    return next((f / name for f in [*folders, CACHE] if (f / name).exists()), None)


def download_weights(quality: int) -> Path:
    """Fetch one weights file (28 MB) from the GitHub release into the cache."""
    path = CACHE / f"latentzip_q{quality}.pt"
    url = URL.format(name=path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")  # renamed only when complete, so a broken download is never loaded

    def progress(blocks, block_size, total):
        done = min(blocks * block_size, total)
        print(f"\rDownloading {path.name}: {done / 1e6:.1f} of {total / 1e6:.1f} MB", end="", file=sys.stderr)

    try:
        urllib.request.urlretrieve(url, partial, progress)
    except (urllib.error.URLError, OSError) as e:
        raise FileNotFoundError(f"no weights for quality {quality}, and {url} could not be downloaded ({e})") from e
    print(file=sys.stderr)
    return partial.rename(path)


def load_weights(quality: int) -> dict:
    """The weights file of one quality level as a dict, on the CPU."""
    if quality not in QUALITIES:
        raise ValueError(f"quality must be 1 to 4, not {quality}")
    path = find_weights(quality) or download_weights(quality)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["format_version"] != FORMAT_VERSION:
        raise ValueError(f"{path} has weights format {weights['format_version']}, expected {FORMAT_VERSION}")
    return weights
