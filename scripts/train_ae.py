"""Train the plain autoencoder on crops (MSE loss only) and report Kodak PSNR.

    .venv/bin/python scripts/train_ae.py   # --crops data/crops_local --kodak data/kodak --minutes 20

Saves kodim23 reconstructions to --out/epoch_NNN.png (epochs 1-5, then every 25th),
the weights to --ckpt, and prints the mean per-image Kodak PSNR of 8-bit outputs.
Kodak is used for evaluation only, never for training.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from latentzip.codec import load_image, tensor_to_image
from latentzip.metrics import psnr
from latentzip.models import Autoencoder


class Crops(Dataset):
    def __init__(self, folder):
        self.paths = sorted(Path(folder).glob("*.png"))
        if not self.paths:
            raise SystemExit(f"no PNG crops in {folder}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i])[0]


@torch.no_grad()
def kodak_psnr(model, kodak, device):
    """Mean of per-image PSNRs, with the output saved as 8-bit like a real decode would be."""
    model.eval()
    scores = []
    for path in sorted(Path(kodak).glob("kodim*.png")):
        x = load_image(path).to(device)
        x_hat = model(x)["x_hat"].clamp(0, 1).mul(255).round().div(255)
        scores.append(psnr(x, x_hat))
    model.train()
    return sum(scores) / len(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops_local")
    ap.add_argument("--kodak", default="data/kodak")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="results/ae")
    ap.add_argument("--ckpt", default="checkpoints/ae.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = Autoencoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(Crops(args.crops), batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    probe = load_image(Path(args.kodak) / "kodim23.png").to(device)

    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    start, epoch = time.time(), 0
    while time.time() - start < args.minutes * 60:
        epoch += 1
        total = 0.0
        for x in loader:
            x = x.to(device, non_blocking=True)
            loss = torch.mean((model(x)["x_hat"] - x) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        mse = total / len(loader)
        print(f"epoch {epoch:3d}  train mse {mse:.5f}  ({-10 * torch.log10(torch.tensor(mse)):.2f} dB)"
              f"  {time.time() - start:.0f}s", flush=True)
        if epoch <= 5 or epoch % 25 == 0:
            with torch.no_grad():
                model.eval()
                tensor_to_image(model(probe)["x_hat"]).save(out / f"epoch_{epoch:03d}.png")
                model.train()

    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"Kodak PSNR after {epoch} epochs: {kodak_psnr(model, args.kodak, device):.2f} dB")


if __name__ == "__main__":
    main()
