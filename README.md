# LatentZip

A neural image codec: it turns a photo into a small `.lz` file and back, using neural networks instead of JPEG's hand-designed rules. The goal is files clearly smaller than JPEG, and roughly as small as WebP, at the same quality on the 24-image Kodak benchmark.

**Status:** Week 1, Days 1–6 of the [3-week build plan](docs/3-week-plan.md) are done. A factorized-prior model (Ballé et al. 2018) is trained and can be tried on any image. The bitstream (range coder), the `.lz` file format and the CLI are not built yet.

## Results so far

The factorized model, trained at λ = 0.013 for 90,000 steps (4.2 h on one Kaggle T4). File sizes are **estimated** from the entropy model's probabilities; a real range coder (Week 2) lands within about 1% of them.

| Test | bpp | PSNR |
|---|---|---|
| 4 held-out DIV2K crops | 0.583 | 30.27 dB |
| Kodak, mean of 24 images | 0.534 | 31.29 dB |
| kodim23 | 0.349 | 34.94 dB (JPEG 32.16, WebP 35.27 at the same size) |

It beats JPEG and roughly ties WebP. The mean-scale hyperprior (Day 7) is the next step.

## Try it on your own image

The weights are not in git. Download them from the Kaggle run (needs a [Kaggle API token](https://www.kaggle.com/settings) in `~/.kaggle/kaggle.json`):

```bash
kaggle kernels output dhruvkshah75/latentzip-factorized-l0013 -p runs/factorized_l0013
cp runs/factorized_l0013/run/last.pt checkpoints/factorized_lambda0.013.pt
```

Then open [`notebooks/try_factorized_prior.ipynb`](notebooks/try_factorized_prior.ipynb), set `IMAGE_PATH`, and run all cells. It shows the input image, the encoded `y` size, the decoded image, and the raw / original / compressed sizes.

For the newer and better hyperprior model, open [`notebooks/try_hyperprior.ipynb`](notebooks/try_hyperprior.ipynb) and set `IMAGE_PATH` and `QUALITY` (1–4). Its weights come from two Kaggle runs:

| File in `checkpoints/` | Quality | Copy of `last.pt` from |
|---|---|---|
| `hyperprior_q1_lambda0.0035.pt` | 1, smallest file | `latentzip-hyperprior-finetunes`, folder `l0035` |
| `hyperprior_q2_lambda0.0067.pt` | 2 | `latentzip-hyperprior-anchors`, folder `l0067` |
| `hyperprior_q3_lambda0.013.pt` | 3 | `latentzip-hyperprior-finetunes`, folder `l0013` |
| `hyperprior_q4_lambda0.025.pt` | 4, best quality | `latentzip-hyperprior-anchors`, folder `l0025` |
| `factorized_lambda0.013.pt` | older baseline model | `latentzip-factorized-l0013`, folder `run` |

In code:

```python
import torch
from latentzip.codec import load_image, tensor_to_image
from latentzip.models import FactorizedPrior

model = FactorizedPrior()
model.load_state_dict(torch.load("checkpoints/factorized_lambda0.013.pt", weights_only=True)["model"])
model.eval()

x = load_image("photo.png")                       # (1, 3, H, W) in [0, 1], any size
with torch.no_grad():
    out = model(x)                                # eval mode: latents are rounded
bpp = -torch.log2(out["likelihoods"]).sum() / (x.shape[2] * x.shape[3])
tensor_to_image(out["x_hat"]).save("photo_out.png")
```

## What's in the repo

| Path | What it is | Day |
|---|---|---|
| `latentzip/codec.py` | exact image ↔ tensor conversion | 1 |
| `latentzip/metrics.py` | bpp, PSNR, MS-SSIM, BD-rate | 2 |
| `latentzip/models.py` | g_a / g_s transforms, `FactorizedPrior` (and the Day 4 plain `Autoencoder`) | 4–5 |
| `latentzip/layers.py` | GDN / IGDN | 5 |
| `latentzip/entropy.py` | factorized entropy model: one learned CDF per channel | 5 |
| `latentzip/loss.py` | rate-distortion loss, bpp + λ·255²·MSE | 5 |
| `scripts/baselines.py` | JPEG and WebP curves on Kodak | 2 |
| `scripts/make_crops.py` | random 256×256 training crops from DIV2K | 3 |
| `scripts/train.py` | training: AMP, checkpoint/resume, held-out validation, CSV log | 6 |
| `scripts/overfit_batch.py`, `scripts/train_ae.py` | one-batch check, Day 4 autoencoder | 4–5 |
| `notebooks/` | worked notebooks for each step, and the try-it notebook | |
| `tests/` | pytest suite (24 tests) | |
| `docs/week1-log.html` | interactive day-by-day log with charts (text version: `week1-log.md`) | |
| `docs/latentzip-explained.html`, `docs/how-the-network-works.md` | how the model works | |

Not built yet: `latentzip/cli.py`, `scripts/evaluate.py`, `scripts/benchmark_speed.py`, `coder/` (C++ range coder) and `demo/` (Gradio comparison).

## Training

Training runs on Kaggle (one T4, about 23,000 steps per hour with AMP) on the 40,000-crop dataset `dhruvkshah75/div2k-latentzip-training`:

```bash
python scripts/train.py --crops /kaggle/input --out /kaggle/working/run --lmbda 0.013 --steps 90000 --max-hours 4.5
```

Locally, `--crops` defaults to `data/crops_local` (made by `scripts/make_crops.py`). A killed run continues with `--resume runs/<name>/last.pt`.

## Planned usage

```bash
latentzip compress photo.png -q 3 -o photo.lz
latentzip decompress photo.lz -o photo_out.png
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Data (`data/`), checkpoints, `runs/` and `results/` are gitignored. Kodak goes in `data/kodak/`, DIV2K in `data/DIV2K_train_HR/`.

## License

MIT
