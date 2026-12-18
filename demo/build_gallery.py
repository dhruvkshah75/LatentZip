"""Build the demo as plain files that any static host (GitHub Pages) can serve. No backend, no uploads.

    python demo/build_gallery.py                       # 24 images x 4 qualities -> demo/gallery/, about 75 MB
    python -m http.server -d demo/gallery 8000         # look at it

Writes the same paths demo/server.py serves: info.json, rd.json and kodak/{name}/..., next to a copy of the page.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

import torch
from PIL import Image

from latentzip.codec import Codec, device_name
from latentzip.weights import QUALITIES
from pipeline import describe, encoded

HERE = Path(__file__).resolve().parent
EXTENSIONS = {"decoded": "png", "jpeg": "jpg", "webp": "webp"}


def build_image(path: Path, codecs: dict[int, Codec], name_of_device: str, out: Path) -> None:
    folder = out / "kodak" / path.stem
    folder.mkdir(parents=True)
    shutil.copy(path, folder / "original.png")
    with Image.open(path) as img:
        img = img.convert("RGB")
    for q, codec in codecs.items():
        result = describe(img, codec, name_of_device, path.stat().st_size)
        files = {name: (f"q{q}.{EXTENSIONS[name]}", data) for name, data in result["images"].items()}
        for filename, data in [*files.values(), (f"q{q}.lz", result["lz"])]:
            (folder / filename).write_bytes(data)
        base = f"kodak/{path.stem}"
        result["images"] = {n: f"{base}/{f}" for n, (f, _) in files.items()} | {"original": f"{base}/original.png"}
        result["lz"] = f"{base}/q{q}.lz"
        (folder / f"q{q}.json").write_text(json.dumps(result))
    img.thumbnail((240, 240))
    (folder / "thumb.jpg").write_bytes(encoded(img, "JPEG", quality=85))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kodak", type=Path, default=HERE.parent / "data" / "kodak")
    ap.add_argument("--out", type=Path, default=HERE / "gallery")
    ap.add_argument("--images", type=int, help="only the first N images, for a quick look")
    args = ap.parse_args()
    paths = sorted(args.kodak.glob("*.png"))[: args.images]
    if not paths:
        raise SystemExit(f"no PNGs in {args.kodak}")
    if args.out.exists():
        if not (args.out / "info.json").exists():  # never wipe a folder this script did not make
            raise SystemExit(f"{args.out} exists and is not a gallery: choose another --out")
        shutil.rmtree(args.out)
    shutil.copytree(HERE / "static", args.out)
    shutil.copy(HERE / "rd.json", args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codecs = {q: Codec.load(q, device) for q in QUALITIES}
    for i, path in enumerate(paths, 1):
        build_image(path, codecs, device_name(device), args.out)
        print(f"\r{i} of {len(paths)} images", end="", flush=True)
    (args.out / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    (args.out / "info.json").write_text(json.dumps({"live": False, "images": [p.stem for p in paths],
                                                    "device": device_name(device)}))
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"\n{args.out}: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
