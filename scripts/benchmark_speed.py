"""How long encoding and decoding take, on this machine's CPU and GPU.

    python scripts/benchmark_speed.py                       # every Kodak image, 10 runs each: a few minutes
    python scripts/benchmark_speed.py --images 4 --runs 3   # a quick look

For each image: one warm-up run, then the mean of --runs runs, from pixels in memory to bytes in memory and back.
"Range coder" is the time inside the C++ coder; "networks" is everything else, nearly all of it the four networks.
h_s runs on the CPU on both rows (see latentzip/codec.py). Close other programs first. Writes results/speed.md.
"""

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch

from latentzip.codec import Codec, compress, decompress, load_image


class TimedTables:
    """Wraps the C++ coder tables and adds up the time spent inside them."""

    def __init__(self, tables):
        self.tables, self.seconds = tables, 0.0

    def _timed(self, method, *args):
        start = time.perf_counter()
        result = method(*args)
        self.seconds += time.perf_counter() - start
        return result

    def encode(self, *args):
        return self._timed(self.tables.encode, *args)

    def decode(self, *args):
        return self._timed(self.tables.decode, *args)


def cpu_name() -> str:
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        return next(line.split(": ")[1] for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def benchmark(device, paths, quality, runs) -> np.ndarray:
    """Mean milliseconds per image: [encode networks, encode coder, decode networks, decode coder]."""
    codec = Codec.load(quality, device)
    codec.z_tables, codec.y_tables = TimedTables(codec.z_tables), TimedTables(codec.y_tables)

    def timed(f, *args):
        codec.z_tables.seconds = codec.y_tables.seconds = 0.0
        start = time.perf_counter()  # no cuda.synchronize needed: the result is already back on the CPU
        result = f(*args)
        total = time.perf_counter() - start
        coder = codec.z_tables.seconds + codec.y_tables.seconds
        return result, (total - coder, coder)

    per_image = []
    for p in paths:
        x = load_image(p)
        times = []
        for _ in range(1 + runs):
            data, encode = timed(compress, x, codec)
            _, decode = timed(decompress, data, {quality: codec})
            times.append(encode + decode)
        per_image.append(np.mean(times[1:], axis=0))  # drop the warm-up
    return np.mean(per_image, axis=0) * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    ap.add_argument("-q", "--quality", type=int, default=3)
    ap.add_argument("--images", type=int, help="only the first N images")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("results/speed.md"))
    args = ap.parse_args()
    paths = sorted(args.kodak.glob("*.png"))[: args.images]
    if not paths:
        raise SystemExit(f"no PNGs in {args.kodak}")

    devices = [("cpu", f"{cpu_name()} ({torch.get_num_threads()} threads)")]
    if torch.cuda.is_available():
        devices.append(("cuda", torch.cuda.get_device_name()))
    lines = ["| Device | Encode | networks | range coder | Decode | networks | range coder |", "|---|---|---|---|---|---|---|"]
    for device, name in devices:
        en, ec, dn, dc = benchmark(device, paths, args.quality, args.runs)
        lines.append(f"| {name} | **{en + ec:.0f} ms** | {en:.0f} ms | {ec:.1f} ms | "
                     f"**{dn + dc:.0f} ms** | {dn:.0f} ms | {dc:.1f} ms |")
    note = (f"\nMean over {len(paths)} Kodak images (768×512), quality {args.quality}, {args.runs} runs each after one "
            f"warm-up. PyTorch {torch.__version__}.\n")
    table = "\n".join(lines) + "\n" + note
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(table)
    print(table)


if __name__ == "__main__":
    main()
