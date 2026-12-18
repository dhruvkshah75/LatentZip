"""Command-line tool.

    latentzip compress photo.png -q 3 -o photo.lz
    latentzip decompress photo.lz -o photo.png
    latentzip eval photo.png -q 3
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")  # no GPU memory warnings: Codec.run falls back to the CPU

import torch
from PIL import UnidentifiedImageError

from latentzip.codec import (Codec, bit_costs, compress, decompress, encode_latents, load_image, read_header,
                             tensor_to_image)
from latentzip.metrics import bpp, ms_ssim, psnr
from latentzip.weights import QUALITIES


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("no CUDA GPU found: use --device cpu")
    return name


def run_compress(args) -> None:
    out = args.output or args.input.with_suffix(".lz")
    x = load_image(args.input)
    data = compress(x, Codec.load(args.quality, args.device))
    out.write_bytes(data)
    print(f"{args.input} -> {out}: {len(data):,} bytes, {bpp(len(data), *x.shape[-2:]):.3f} bits per pixel")


def run_decompress(args) -> None:
    out = args.output or args.input.with_suffix(".png")
    data = args.input.read_bytes()
    head = read_header(data)
    codec = Codec.load(head["quality"], args.device)
    tensor_to_image(decompress(data, {codec.quality: codec})).save(out)
    print(f"{args.input} -> {out}: {head['width']} x {head['height']}, quality {head['quality']}")


def run_eval(args) -> None:
    x = load_image(args.input)
    h, w = x.shape[-2:]
    codec = Codec.load(args.quality, args.device)
    compress(x, codec)  # warm-up: the first run on a GPU also sets it up
    t0 = time.perf_counter()
    data = compress(x, codec)
    t1 = time.perf_counter()
    x_hat = decompress(data, {args.quality: codec})
    t2 = time.perf_counter()
    x_hat = x_hat.mul(255).round().div(255)  # as a saved PNG would be
    estimate = sum(b.sum().item() for b in bit_costs(encode_latents(x, codec), codec)) / 8
    # MS-SSIM halves the image four times, so it needs more than 160 pixels a side
    similarity = f"{ms_ssim(x, x_hat):.4f}" if min(h, w) > 160 else "needs an image over 160 px a side"
    quality_db = psnr(x, x_hat)
    print(f"image           {w} x {h}, quality {args.quality}, on {args.device}")
    print(f"size            {len(data):,} bytes, {bpp(len(data), h, w):.3f} bpp ({w * h * 3 / len(data):.0f}x below raw)")
    print(f"estimated size  {estimate:,.0f} bytes (real is {len(data) / estimate - 1:+.2%})")
    print(f"PSNR            {'exact' if math.isinf(quality_db) else f'{quality_db:.2f} dB'}")
    print(f"MS-SSIM         {similarity}")
    print(f"time            encode {(t1 - t0) * 1e3:.0f} ms, decode {(t2 - t1) * 1e3:.0f} ms")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="latentzip", description="Neural image codec: photos to .lz files and back.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, run, help, quality=False, output=None):
        p = commands.add_parser(name, help=help, description=help)
        p.add_argument("input", type=Path)
        if quality:
            p.add_argument("-q", "--quality", type=int, choices=QUALITIES, default=3,
                           help="1 is the smallest file, 4 the best quality (default 3)")
        if output:
            p.add_argument("-o", "--output", type=Path, help=output)
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.set_defaults(run=run)

    add("compress", run_compress, "Compress an image to a .lz file.", quality=True, output="default: input name with .lz")
    add("decompress", run_decompress, "Turn a .lz file back into an image.", output="default: input name with .png")
    add("eval", run_eval, "Compress and decode in memory; print size, quality and time.", quality=True)
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.device = pick_device(args.device)
        args.run(args)
    except UnidentifiedImageError:
        sys.exit(f"latentzip: {args.input} is not an image this program can read")
    except (OSError, ValueError) as e:
        sys.exit(f"latentzip: {e}")


if __name__ == "__main__":
    main()
