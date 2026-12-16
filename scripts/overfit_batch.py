"""Sanity check: train a model (--model factorized | hyperprior) on one fixed batch and watch loss and bpp fall.

    .venv/bin/python scripts/overfit_batch.py   # --crops data/crops_local --steps 500 --lmbda 0.013

A model that cannot fit 8 images has a bug; one that does should reach bpp < 1 within a
few hundred steps. Prints loss, bpp and PSNR every 50 steps.

The entropy model gets its own, higher learning rate (--lr-entropy): its curves start
wide (about -10 to 10) and need to tighten fast, while g_a / g_s diverge above about 1e-4.
"""

import argparse
from pathlib import Path

import torch

from latentzip.codec import load_image
from latentzip.loss import RateDistortionLoss
from latentzip.models import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops_local")
    ap.add_argument("--model", default="factorized", choices=list(MODELS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-entropy", type=float, default=1e-2)
    ap.add_argument("--lmbda", type=float, default=0.013)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    paths = sorted(Path(args.crops).glob("*.png"))[: args.batch]
    x = torch.cat([load_image(p) for p in paths]).to(device)
    model = MODELS[args.model]().to(device)
    criterion = RateDistortionLoss(args.lmbda)
    entropy = list(model.entropy.parameters())
    others = [p for n, p in model.named_parameters() if not n.startswith("entropy.")]
    opt = torch.optim.Adam([{"params": others, "lr": args.lr}, {"params": entropy, "lr": args.lr_entropy}])

    for step in range(args.steps + 1):
        r = criterion(model(x), x)
        if step % 50 == 0:
            psnr = -10 * torch.log10(r["mse"]).item()
            print(f"step {step:4d}  loss {r['loss'].item():8.3f}  bpp {r['bpp'].item():.3f}  psnr {psnr:.2f} dB",
                  flush=True)
        opt.zero_grad()
        r["loss"].backward()
        opt.step()


if __name__ == "__main__":
    main()
