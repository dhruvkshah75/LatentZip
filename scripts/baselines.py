"""Encode Kodak with JPEG and WebP at quality 5-95, save the RD table and plots.

Usage: python scripts/baselines.py [--kodak data/kodak] [--out results]
"""

import argparse
import csv
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from latentzip.codec import load_image
from latentzip.metrics import bd_rate, bpp, ms_ssim, psnr

QUALITIES = range(5, 100, 5)  # Pillow advises against JPEG quality above 95
CODECS = ["JPEG", "WEBP"]


def measure(img: Image.Image, x, fmt: str, quality: int):
    """Encode with Pillow defaults, decode from the bytes, return (bpp, psnr, ms_ssim)."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=quality)
    num_bytes = buf.tell()
    buf.seek(0)
    x_hat = load_image(buf)
    return bpp(num_bytes, img.height, img.width), psnr(x, x_hat), ms_ssim(x, x_hat)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    paths = sorted(args.kodak.glob("kodim*.png"))
    if not paths:
        raise SystemExit(f"no kodim*.png in {args.kodak}")
    args.out.mkdir(parents=True, exist_ok=True)

    images = []
    for p in paths:
        with Image.open(p) as im:
            images.append((im.convert("RGB"), load_image(p)))

    # one row per (codec, quality): mean over images of per-image bpp, PSNR, MS-SSIM
    rows = []
    for fmt in CODECS:
        for q in QUALITIES:
            per_image = np.array([measure(img, x, fmt, q) for img, x in images])
            rows.append((fmt, q, *per_image.mean(axis=0)))
        print(f"{fmt} done")

    csv_path = args.out / "baselines_kodak.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["codec", "quality", "bpp", "psnr", "ms_ssim"])
        w.writerows([c, q, f"{b:.6f}", f"{p:.6f}", f"{m:.6f}"] for c, q, b, p, m in rows)

    curves = {c: np.array([r[2:] for r in rows if r[0] == c]) for c in CODECS}  # cols: bpp, psnr, ms_ssim

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for codec, marker in zip(CODECS, "os"):
        b, p, m = curves[codec].T
        ax1.plot(b, p, marker=marker, ms=4, label=codec)
        ax2.plot(b, -10 * np.log10(1 - m), marker=marker, ms=4, label=codec)
    ax1.set(xlabel="bpp", ylabel="PSNR (dB)", title="Kodak: PSNR vs bpp")
    ax2.set(xlabel="bpp", ylabel="MS-SSIM (dB)", title="Kodak: MS-SSIM vs bpp")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    png_path = args.out / "baselines_kodak.png"
    fig.savefig(png_path, dpi=150)

    jpeg, webp = curves["JPEG"], curves["WEBP"]
    bd = bd_rate(jpeg[:, 0], jpeg[:, 1], webp[:, 0], webp[:, 1])
    print(f"wrote {csv_path} and {png_path}")
    print(f"BD-rate (PSNR) of WebP vs JPEG: {bd:+.2f}%")


if __name__ == "__main__":
    main()
