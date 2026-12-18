"""Every Kodak result of the trained codec, from real .lz files.

    python scripts/evaluate.py --all                              # tables and figures, under a minute on a GPU
    python scripts/evaluate.py --estimated checkpoints/X.pt       # one training checkpoint, estimated bits

--all compresses and decodes the 24 images at all four qualities, then writes
    results/kodak_per_image.csv    one row per image and quality
    results/kodak_results.md       size and quality per level, real against estimated size, BD-rates
    demo/rd.json                   the same numbers, for the web demo
    docs/images/rd-psnr.png, rd-ms-ssim.png, inside-kodim23.png
It needs data/kodak/ and the weights (latentzip/weights.py). The JPEG and WebP curves come from
results/baselines_kodak.csv, which scripts/baselines.py makes; --all runs it if the file is missing.

--estimated works on any checkpoint from train.py, also the factorized model: bpp is the sum of -log2(likelihood)
before any range coder. It appends one row to results/learned_kodak.csv.

The decoded image is rounded to 8 bits, as a saved PNG would be. Averages are over the 24 images.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from latentzip.codec import Codec, bit_costs, decompress, encode_latents, load_image, pack
from latentzip.metrics import bd_rate, bpp, ms_ssim, ms_ssim_db, psnr
from latentzip.models import MODELS
from latentzip.weights import QUALITIES, load_weights

IMAGES = Path("docs/images")
COLORS = {"LatentZip": "#257de0", "WebP": "#f47230", "JPEG": "#00b894"}  # colour-blind safe, checked as a set
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#8c1a1b"])


def round_8bit(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0, 1).mul(255).round().div(255)


def real_rows(paths, device) -> list[dict]:
    """One dict per image and quality: real bytes, estimated bits, PSNR, MS-SSIM."""
    images = [load_image(p) for p in paths]
    rows = []
    for q in QUALITIES:
        codec = Codec.load(q, device)
        for p, x in zip(paths, images):
            latents = encode_latents(x, codec)
            data = pack(latents, codec)
            x_hat = round_8bit(decompress(data, {q: codec}))
            h, w = x.shape[-2:]
            bits = sum(b.sum().item() for b in bit_costs(latents, codec))
            a, b = x.to(device), x_hat.to(device)
            rows.append({"image": p.stem, "quality": q, "bytes": len(data), "bpp": bpp(len(data), h, w),
                         "bpp_estimated": bits / (h * w), "psnr": psnr(a, b), "ms_ssim": ms_ssim(a, b)})
        print(f"quality {q} done", flush=True)
    return rows


def baseline_curves(path: Path) -> dict[str, np.ndarray]:
    """{"JPEG": (19, 3), "WebP": (19, 3)} with columns bpp, PSNR, MS-SSIM, from baselines.py's CSV."""
    if not path.exists():
        print("no JPEG and WebP curves yet: running scripts/baselines.py")
        subprocess.run([sys.executable, Path(__file__).with_name("baselines.py"), "--out", path.parent], check=True)
    rows = list(csv.DictReader(open(path)))
    return {name: np.array([[float(r[c]) for c in ("bpp", "psnr", "ms_ssim")] for r in rows if r["codec"] == key])
            for name, key in (("JPEG", "JPEG"), ("WebP", "WEBP"))}


def rd_figure(curves, column, scale, ylabel, ylim, path):
    """One metric against bits per pixel, LatentZip over the two classic codecs."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, curve in curves.items():
        own = name == "LatentZip"
        x, y = curve[:, 0], scale(curve[:, column])
        ax.plot(x, y, color=COLORS[name], lw=2, marker="o", ms=8 if own else 5, mec="white", mew=1.5 if own else 1,
                label=name, zorder=3 if own else 2)
        i = -1 if own else np.searchsorted(x, 0.95)
        ax.annotate(name, (x[i], y[i]), xytext=(8, 2 if own else -14), textcoords="offset points", color=INK)
    ax.set(xlim=(0.15, 1.5), ylim=ylim)
    ax.set_xlabel("Bits per pixel (real file size)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title("Kodak, mean of 24 images", loc="left", color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def inside_figure(image: Path, quality: int, device: str, path: Path):
    """One image with a latent channel, its predicted sigma, and where the file spends its bits."""
    codec = Codec.load(quality, device)
    x = load_image(image)
    latents = encode_latents(x, codec)
    _, y_bits = bit_costs(latents, codec)
    c = int(y_bits.sum(dim=(0, 2, 3)).argmax())  # the channel the file spends most on
    y_map, sigma = latents.y_hat[0, c], latents.scales[0, c].clamp_min(0.11)
    total = y_bits[0].sum(dim=0)
    limit = y_map.abs().max().item()
    panels = [
        (x[0].permute(1, 2, 0), {}, f"{image.stem}", None),
        (y_map, {"cmap": BLUE_RED, "vmin": -limit, "vmax": limit}, f"Latent y, channel {c} of 192", "value"),
        (sigma, {"cmap": BLUES, "vmin": 0}, f"Predicted spread σ, channel {c}", "σ"),
        (total, {"cmap": BLUES, "vmin": 0}, "Where the bits go, all channels", "bits per 16×16 block"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    for ax, (data, style, title, unit) in zip(axes.flat, panels):
        shown = ax.imshow(data, interpolation="nearest", **style)
        ax.set_title(title, loc="left", color=INK)
        ax.axis("off")
        if unit:
            bar = fig.colorbar(shown, ax=ax, fraction=0.031, pad=0.02)
            bar.set_label(unit, color=MUTED)
            bar.outline.set_visible(False)
            bar.ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def markdown(levels, rates) -> str:
    lines = ["| Quality | λ | bpp (real) | bpp (estimated) | Gap | PSNR | MS-SSIM |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {v['quality']} | {v['lmbda']} | {v['bpp']:.3f} | {v['bpp_estimated']:.3f} | "
              f"{v['bpp'] / v['bpp_estimated'] - 1:+.2%} | {v['psnr']:.2f} dB | {v['ms_ssim']:.4f} |" for v in levels]
    lines += ["", "| BD-rate of LatentZip | PSNR | MS-SSIM |", "|---|---|---|"]
    lines += [f"| against {name} | {r['psnr']:+.1f}% | {r['ms_ssim']:+.1f}% |" for name, r in rates.items()]
    return "\n".join(lines) + "\n"


def evaluate_all(args, device):
    paths = sorted(args.kodak.glob("*.png"))
    if not paths:
        raise SystemExit(f"no PNGs in {args.kodak}: download Kodak first (see the README)")
    args.results.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)

    rows = real_rows(paths, device)
    with open(args.results / "kodak_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    columns = ("bpp", "bpp_estimated", "psnr", "ms_ssim")
    levels = [{"quality": q, "lmbda": load_weights(q)["lmbda"],
               **{c: float(np.mean([r[c] for r in rows if r["quality"] == q])) for c in columns}} for q in QUALITIES]
    ours = np.array([[v["bpp"], v["psnr"], v["ms_ssim"]] for v in levels])
    baselines = baseline_curves(args.results / "baselines_kodak.csv")
    rates = {name: {"psnr": bd_rate(b[:, 0], b[:, 1], ours[:, 0], ours[:, 1]),
                    "ms_ssim": bd_rate(b[:, 0], ms_ssim_db(b[:, 2]), ours[:, 0], ms_ssim_db(ours[:, 2]))}
             for name, b in baselines.items()}

    table = markdown(levels, rates)
    (args.results / "kodak_results.md").write_text(table)
    print("\n" + table)
    curves = {"LatentZip": ours, **baselines}
    Path("demo/rd.json").write_text(json.dumps({
        "curves": {n: [[round(v, 5) for v in point] for point in c.tolist()] for n, c in curves.items()},
        "bd_rate": rates}, indent=1) + "\n")
    rd_figure(curves, 1, lambda v: v, "PSNR (dB)", (24, 37), IMAGES / "rd-psnr.png")
    rd_figure(curves, 2, ms_ssim_db, "MS-SSIM (dB)", (8, 20), IMAGES / "rd-ms-ssim.png")
    inside_figure(args.kodak / "kodim23.png", 3, device, IMAGES / "inside-kodim23.png")


@torch.no_grad()
def evaluate_estimated(args, device):
    state = torch.load(args.estimated, map_location=device, weights_only=True)
    name = state["args"].get("model", "factorized")  # Day 6 checkpoints predate --model
    model = MODELS[name]().to(device).eval()
    model.load_state_dict(state["model"])
    rows = []
    for p in sorted(args.kodak.glob("*.png")):
        x = load_image(p).to(device)
        out = model(x)
        ls = out["likelihoods"]
        bits = sum(-torch.log2(l).sum() for l in (ls.values() if isinstance(ls, dict) else [ls])).item()
        x_hat = round_8bit(out["x_hat"])
        rows.append((bits / (x.shape[2] * x.shape[3]), psnr(x, x_hat), ms_ssim(x, x_hat)))
    value, p, s = np.mean(rows, axis=0)
    curve = baseline_curves(args.results / "baselines_kodak.csv")["JPEG"]
    jpeg = float(np.interp(value, curve[:, 0], curve[:, 1]))  # JPEG's PSNR at this bpp
    print(f"{name}  lambda {state['args']['lmbda']}  step {state['step']}  on {len(rows)} Kodak images")
    print(f"  {value:.4f} bpp (estimated)  {p:.2f} dB  MS-SSIM {s:.4f}")
    print(f"  JPEG at the same bpp: {jpeg:.2f} dB  ->  {p - jpeg:+.2f} dB")

    out = args.results / "learned_kodak.csv"
    new = not out.exists()
    with open(out, "a") as f:
        if new:
            f.write("model,lmbda,step,bpp,psnr,ms_ssim,jpeg_psnr_same_bpp\n")
        f.write(f"{name},{state['args']['lmbda']},{state['step']},{value:.6f},{p:.6f},{s:.6f},{jpeg:.6f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="every result, from real .lz files")
    mode.add_argument("--estimated", metavar="CKPT", help="score one training checkpoint with estimated bits")
    ap.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (evaluate_all if args.all else evaluate_estimated)(args, device)


if __name__ == "__main__":
    main()
