"""Train a model (--model factorized | hyperprior) on the crops with loss = bpp + lambda * 255^2 * MSE.

    .venv/bin/python scripts/train.py --crops data/crops_local --steps 200        # laptop smoke test
    python scripts/train.py --crops /kaggle/input --out /kaggle/working/run --steps 100000 --max-hours 4

Step vs epoch: one step = one batch of --batch crops through the model and one optimiser update.
One epoch = every training crop seen once = len(train crops) / batch steps
(39,800 / 16 = 2,487 steps on Kaggle). Training is counted in steps, not epochs.

- Validation: every crop of the last --val-photos photos is held out of training; crop _000 of each
  is scored every --log-every steps with rounded latents, like a real decode (8-bit output).
- AMP (CUDA only): g_a / g_s convolutions in float16; GDN's norm and the entropy model stay float32.
- Learning rates: --lr for g_a / g_s, --lr-entropy for the entropy CDFs (Day 5 finding),
  both x0.1 for the last 10% of steps. Gradients are clipped to norm 1.
- Checkpoint (model, optimiser, AMP scaler, step) every --ckpt-minutes and on exit, to OUT/last.pt.
  --resume PATH continues from it; log rows after the checkpoint's step are dropped, so they don't repeat.
- Fine-tune: --init PATH loads only the model weights (e.g. an anchor at another lambda) and starts at step 0
  with a fresh optimiser.

Outputs in --out: last.pt, log.csv, train_batch.png (one batch, as the model sees it),
val_NNNNNNN.png every --image-every steps (top row: originals, bottom row: decoded).
"""

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from latentzip.codec import load_image
from latentzip.loss import RateDistortionLoss
from latentzip.models import MODELS

COLUMNS = "step,train_loss,train_bpp,train_psnr,val_loss,val_bpp,val_psnr,lr,steps_per_s,hours"


class Crops(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i])[0]


def split(folder, val_photos):
    """Crops are named <photo>_<k>.png. The last val_photos photos are validation, all others training."""
    paths = sorted(Path(folder).rglob("*.png"), key=lambda p: p.name)
    if not paths:
        raise SystemExit(f"no PNG crops under {folder}")
    photos = sorted({p.stem.rsplit("_", 1)[0] for p in paths})
    held = set(photos[-val_photos:])
    train = [p for p in paths if p.stem.rsplit("_", 1)[0] not in held]
    val = [p for p in paths if p.stem.rsplit("_", 1)[0] in held and p.stem.endswith("_000")]
    return train, val


@torch.no_grad()
def validate(model, criterion, x):
    model.eval()
    out = model(x)
    r = criterion(out, x)
    model.train()
    x_hat = out["x_hat"].clamp(0, 1).mul(255).round().div(255)  # what a real decode would save
    return r["loss"].item(), r["bpp"].item(), -10 * math.log10(F.mse_loss(x_hat, x).item()), x_hat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops_local")
    ap.add_argument("--model", default="factorized", choices=list(MODELS))
    ap.add_argument("--out", default="runs/factorized")
    ap.add_argument("--lmbda", type=float, default=0.013)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100_000, help="total steps; the LR drops at 90%% of this")
    ap.add_argument("--max-hours", type=float, default=11.5, help="save and stop after this long (Kaggle: 12 h)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-entropy", type=float, default=1e-2)
    ap.add_argument("--val-photos", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--image-every", type=int, default=5000)
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--resume")
    ap.add_argument("--init", help="start from these model weights only (fine-tune); not with --resume")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not args.no_amp
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_paths, val_paths = split(args.crops, args.val_photos)
    x_val = torch.cat([load_image(p) for p in val_paths]).to(device)
    loader = DataLoader(Crops(train_paths), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=device == "cuda", persistent_workers=args.workers > 0)

    model = MODELS[args.model]().to(device)
    entropy = list(model.entropy.parameters())
    others = [p for n, p in model.named_parameters() if not n.startswith("entropy.")]
    opt = torch.optim.Adam([{"params": others}, {"params": entropy}])
    base_lrs = (args.lr, args.lr_entropy)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    criterion = RateDistortionLoss(args.lmbda)

    step, log_path, ckpt = 0, out / "log.csv", out / "last.pt"
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
    if log_path.exists():  # keep rows up to the resumed step only
        rows = log_path.read_text().splitlines()[1:]
        log_path.write_text("\n".join([COLUMNS] + [r for r in rows if int(r.split(",")[0]) <= step]) + "\n")
    else:
        log_path.write_text(COLUMNS + "\n")

    def save():
        tmp = ckpt.with_suffix(".tmp")  # write then rename: a kill mid-save never leaves a broken last.pt
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "args": vars(args)}, tmp)
        tmp.replace(ckpt)

    print(f"{len(train_paths):,} training crops ({len(train_paths) // args.batch:,} steps per epoch), "
          f"{len(val_paths)} validation crops, {device}, AMP {amp}, resuming at step {step}", flush=True)
    start = last_ckpt = last_log = time.time()
    sums, n, log_step, done = torch.zeros(3, device=device), 0, step, step >= args.steps
    while not done:
        for x in loader:
            x = x.to(device, non_blocking=True)
            if step == 0:
                save_image(x, out / "train_batch.png", nrow=8)
            lr_scale = 0.1 if step >= 0.9 * args.steps else 1.0
            for group, lr in zip(opt.param_groups, base_lrs):
                group["lr"] = lr * lr_scale

            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                result = model(x)
            r = criterion(result, x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(r["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            sums += torch.stack([r["loss"], r["bpp"], r["mse"]]).detach()  # no .item(): avoids a GPU sync per step
            n += 1

            if step % args.log_every == 0 or step == args.steps:
                loss, bpp, mse = (sums / n).tolist()
                v_loss, v_bpp, v_psnr, x_hat = validate(model, criterion, x_val)
                now = time.time()
                speed = (step - log_step) / (now - last_log)
                row = (f"{step},{loss:.4f},{bpp:.4f},{-10 * math.log10(mse):.2f},{v_loss:.4f},{v_bpp:.4f},"
                       f"{v_psnr:.2f},{args.lr * lr_scale:.1e},{speed:.2f},{(now - start) / 3600:.3f}")
                with log_path.open("a") as f:
                    f.write(row + "\n")
                print(f"step {step:7d}  loss {loss:7.3f}  bpp {bpp:.3f}  | val bpp {v_bpp:.3f}  "
                      f"psnr {v_psnr:.2f} dB  | {speed:.2f} steps/s", flush=True)
                if step % args.image_every == 0 or step == args.steps:
                    save_image(torch.cat([x_val, x_hat]), out / f"val_{step:07d}.png", nrow=len(x_val))
                sums.zero_()
                n, log_step, last_log = 0, step, now
            if time.time() - last_ckpt > args.ckpt_minutes * 60:
                save()
                last_ckpt = time.time()
            if step >= args.steps or time.time() - start > args.max_hours * 3600:
                done = True
                break
    save()
    print(f"saved {ckpt} at step {step}", flush=True)


if __name__ == "__main__":
    main()
