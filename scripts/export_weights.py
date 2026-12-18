"""Turn training checkpoints into the weights files the codec loads (and the GitHub release ships).

    python scripts/export_weights.py            # checkpoints/hyperprior_q*_lambda*.pt -> release/latentzip_q*.pt

Keeps the float32 weights, drops the optimiser state (84 MB -> 28 MB), and adds the integer tables for z, so
every encoder and decoder uses the same ones. latentzip/weights.py describes the format.
"""

import argparse
import re
from pathlib import Path

import torch

from latentzip.entropy import factorized_tables
from latentzip.models import M, MeanScaleHyperprior, N
from latentzip.weights import FORMAT_VERSION


def export(checkpoint: Path, out: Path) -> Path:
    quality = int(re.search(r"_q(\d)_", checkpoint.name).group(1))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = {"n": N, "m": M}
    model = MeanScaleHyperprior(**config)
    model.load_state_dict(state["model"])
    path = out / f"latentzip_q{quality}.pt"
    torch.save({
        "format_version": FORMAT_VERSION,
        "quality": quality,
        "lmbda": state["args"]["lmbda"],
        "config": config,
        "model": {k: v.float() for k, v in model.state_dict().items()},
        "z_tables": factorized_tables(model.entropy),
    }, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    ap.add_argument("--out", type=Path, default=Path("release"))
    args = ap.parse_args()
    paths = sorted(args.checkpoints.glob("hyperprior_q*_lambda*.pt"))
    if not paths:
        raise SystemExit(f"no hyperprior_q*_lambda*.pt in {args.checkpoints}")
    args.out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        path = export(p, args.out)
        print(f"{p} -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
