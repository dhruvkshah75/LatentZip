"""Do .lz files decode to exactly the latents that were encoded, whatever decodes them?

    python scripts/check_determinism.py            # 24 Kodak images x 4 qualities = 96 files, about a minute

Three checks, each comparing z_hat, k and the table indexes bit for bit:
    same machine    encode and decode on the CPU
    cross device    encode with the networks on the GPU, decode with everything on the CPU
    other kernels   decode the GPU's files on one thread without oneDNN, as a stand-in for another CPU

Needs a CUDA GPU for the last two. Saves results/determinism.csv (one row per file, sizes included) and prints
"X of 96 files decode identically" for each check. A failure prints where the first difference is.
"""

import argparse
import contextlib
import csv
from pathlib import Path

import torch

from latentzip.codec import Codec, bit_costs, encode_latents, load_image, pack, unpack
from latentzip.entropy import scale_index
from latentzip.weights import QUALITIES


@contextlib.contextmanager
def other_kernels():
    """Plain PyTorch convolutions on one thread instead of Intel's oneDNN: a different order of float operations."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.backends.mkldnn.flags(enabled=False):
        yield
    torch.set_num_threads(threads)


def first_difference(sent, got) -> str:
    """'' if the latents are identical, else where they first differ and the table index on both sides."""
    for name in ("z_hat", "k"):
        a, b = getattr(sent, name).flatten(), getattr(got, name).flatten()
        if not torch.equal(a, b):
            i = int((a != b).nonzero()[0])
            text = f"{name}[{i}]: sent {a[i]}, got {b[i]}"
            break
    else:
        text = ""
    si, gi = scale_index(sent.scales).flatten(), scale_index(got.scales).flatten()
    if not torch.equal(si, gi):
        j = int((si != gi).nonzero()[0])
        text += f" first table index to differ: [{j}] {si[j]} vs {gi[j]}, sigma {sent.scales.flatten()[j]:.9g}"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    ap.add_argument("--out", type=Path, default=Path("results/determinism.csv"))
    args = ap.parse_args()
    paths = sorted(args.kodak.glob("*.png"))
    gpu = torch.cuda.is_available()
    checks = ["same machine"] + (["cross device", "other kernels"] if gpu else [])
    if not gpu:
        print("no CUDA GPU: only the same-machine check runs")

    rows, passed = [], dict.fromkeys(checks, 0)
    for q in QUALITIES:
        cpu = Codec.load(q)
        cuda = Codec.load(q, "cuda") if gpu else None
        for p in paths:
            x = load_image(p)
            sent = encode_latents(x, cpu)
            data = pack(sent, cpu)
            problems = {"same machine": first_difference(sent, unpack(data, {q: cpu})[0])}
            if gpu:
                sent_gpu = encode_latents(x, cuda)
                data_gpu = pack(sent_gpu, cuda)
                problems["cross device"] = first_difference(sent_gpu, unpack(data_gpu, {q: cpu})[0])
                with other_kernels():
                    problems["other kernels"] = first_difference(sent_gpu, unpack(data_gpu, {q: cpu})[0])
            for name, problem in problems.items():
                passed[name] += not problem
                if problem:
                    print(f"{p.name} q{q}, {name}: {problem}")
            estimate = sum(b.sum().item() for b in bit_costs(sent, cpu)) / 8
            rows.append([p.name, q, len(data), f"{estimate:.1f}", *(not problems[c] for c in checks)])
        r = [(int(row[2]), float(row[3])) for row in rows if row[1] == q]
        gaps = [a / b - 1 for a, b in r]
        print(f"quality {q}: real size over estimate {sum(a for a, _ in r) / sum(b for _, b in r) - 1:+.2%}, "
              f"per image {min(gaps):+.2%} to {max(gaps):+.2%}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows([["image", "quality", "bytes", "estimated_bytes", *checks], *rows])
    for name in checks:
        print(f"{name}: {passed[name]} of {len(rows)} files decode identically")
    raise SystemExit(any(n != len(rows) for n in passed.values()))


if __name__ == "__main__":
    main()
