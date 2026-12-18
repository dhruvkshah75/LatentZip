"""Score a trained checkpoint on Kodak with estimated bits, and compare it to JPEG at the same bpp.

    .venv/bin/python scripts/evaluate.py checkpoints/factorized_lambda0.013.pt

bpp is estimated: the sum of -log2(likelihood) of the rounded latents, before any range coder.
The output is clamped and rounded to 8 bits, as a saved PNG would be. Averages are over the
24 images (the same as results/baselines_kodak.csv). Appends one row to --out.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from latentzip.codec import load_image
from latentzip.metrics import ms_ssim, psnr
from latentzip.models import MODELS


@torch.no_grad()
def evaluate(model, paths, device):
    rows = []
    for p in paths:
        x = load_image(p).to(device)
        out = model(x)
        ls = out["likelihoods"]
        bits = sum(-torch.log2(l).sum() for l in (ls.values() if isinstance(ls, dict) else [ls])).item()
        x_hat = out["x_hat"].clamp(0, 1).mul(255).round().div(255)
        rows.append((bits / (x.shape[2] * x.shape[3]), psnr(x, x_hat), ms_ssim(x, x_hat)))
    return np.mean(rows, axis=0)


def jpeg_psnr_at(bpp_value, baselines):
    """JPEG's PSNR at this bpp, read off its Kodak curve by linear interpolation."""
    rows = sorted((float(r["bpp"]), float(r["psnr"])) for r in csv.DictReader(open(baselines)) if r["codec"] == "JPEG")
    return float(np.interp(bpp_value, *zip(*rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--kodak", default="data/kodak")
    ap.add_argument("--baselines", default="results/baselines_kodak.csv")
    ap.add_argument("--out", default="results/learned_kodak.csv")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    name = state["args"].get("model", "factorized")  # Day 6 checkpoints predate --model
    model = MODELS[name]().to(device).eval()
    model.load_state_dict(state["model"])

    paths = sorted(Path(args.kodak).glob("*.png"))
    bpp_value, p, s = evaluate(model, paths, device)
    jpeg = jpeg_psnr_at(bpp_value, args.baselines)
    print(f"{name}  lambda {state['args']['lmbda']}  step {state['step']}  on {len(paths)} Kodak images")
    print(f"  {bpp_value:.4f} bpp (estimated)  {p:.2f} dB  MS-SSIM {s:.4f}")
    print(f"  JPEG at the same bpp: {jpeg:.2f} dB  ->  {p - jpeg:+.2f} dB")

    new = not Path(args.out).exists()
    with open(args.out, "a") as f:
        if new:
            f.write("model,lmbda,step,bpp,psnr,ms_ssim,jpeg_psnr_same_bpp\n")
        f.write(f"{name},{state['args']['lmbda']},{state['step']},{bpp_value:.6f},{p:.6f},{s:.6f},{jpeg:.6f}\n")


if __name__ == "__main__":
    main()
