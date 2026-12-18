# Train a model

You do not need this to use the codec: the released weights are enough. Training one quality level takes about 8.5 hours on one NVIDIA T4, which Kaggle offers for free.

## Data

The models learned from [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), 800 high-resolution photos. Download the training set and cut it into 40,000 crops of 256 × 256:

```bash
python scripts/make_crops.py data/DIV2K_train_HR data/crops
```

DIV2K is for academic use. The crops of the last 4 photos are kept out of training and used for validation.

## From scratch

```bash
python scripts/train.py --model hyperprior --crops data/crops --lmbda 0.025 --steps 200000 --out runs/q4
```

| Setting | Value |
|---|---|
| Batch | 16 crops |
| Optimiser | Adam, learning rate 1e-4 for the networks and 1e-2 for the probability curves of `z` |
| Schedule | both learning rates × 0.1 for the last 10% of the steps |
| Precision | mixed; GDN and everything that counts bits stay in float32 |
| Gradient clipping | norm 1 |

`runs/q4/log.csv` has the loss, bits per pixel and PSNR; `val_*.png` shows decoded crops next to the originals. A run can be stopped and continued with `--resume runs/q4/last.pt`.

**What to expect.** Bits per pixel rises for the first 10,000 steps or so, then falls slowly while PSNR keeps climbing.

## Another quality level

Start from a finished model. Most of the change happens in the first 10,000 steps:

```bash
python scripts/train.py --model hyperprior --crops data/crops --lmbda 0.013 --steps 140000 --init runs/q4/last.pt --out runs/q3
```

Qualities 4 and 2 were trained from scratch. Qualities 3 and 1 were fine-tuned from them.

## Use it in the codec

```bash
cp runs/q3/last.pt checkpoints/hyperprior_q3_lambda0.013.pt
python scripts/evaluate.py --estimated checkpoints/hyperprior_q3_lambda0.013.pt    # quick check
python scripts/export_weights.py                                                   # writes release/latentzip_q3.pt
python scripts/check_determinism.py
```

`export_weights.py` drops the optimiser state (84 MB becomes 28 MB) and adds the integer tables for `z`. The codec finds files in `release/` by itself.

!!! warning
    A file written with one set of weights cannot be read with another. Do not replace the weights of a quality level that people already have files for.
