"""Cut random square crops from a folder of photos and save them as PNG.

Usage: python scripts/make_crops.py SRC OUT [--per-image 50] [--size 256]
           [--limit N] [--downsample] [--seed 0] [--workers 4]

Crops are named <photo>_<k>.png and come from a fixed seed, so a re-run makes
the same files. Old *.png files in OUT are deleted first, so runs never pile up.
"""

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg"}


def crop_one(job):
    """Open one photo and save its crops; return how many were saved."""
    i, path, out, per_image, size, downsample, seed = job
    img = Image.open(path).convert("RGB")
    if downsample:
        img = img.resize((img.width // 2, img.height // 2), Image.BICUBIC)
    if img.width < size or img.height < size:
        return 0
    rng = random.Random(seed * 1_000_003 + i)  # per-photo seed: same crops whatever the worker order
    for k in range(per_image):
        x = rng.randint(0, img.width - size)
        y = rng.randint(0, img.height - size)
        img.crop((x, y, x + size, y + size)).save(out / f"{path.stem}_{k:03d}.png")
    return per_image


def make_crops(src, out, per_image=50, size=256, limit=None, downsample=False, seed=0, workers=4):
    src, out = Path(src), Path(out)
    photos = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS)[:limit]
    if not photos:
        raise SystemExit(f"no images found in {src}")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    jobs = [(i, p, out, per_image, size, downsample, seed) for i, p in enumerate(photos)]
    total = 0
    with Pool(workers) as pool:
        for n, saved in enumerate(pool.imap_unordered(crop_one, jobs), 1):
            total += saved
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} photos, {total} crops", flush=True)
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--per-image", type=int, default=50)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N photos")
    ap.add_argument("--downsample", action="store_true", help="halve each photo before cropping")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    make_crops(a.src, a.out, a.per_image, a.size, a.limit, a.downsample, a.seed, a.workers)
