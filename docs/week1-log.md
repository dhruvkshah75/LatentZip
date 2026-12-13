# Week 1 log

What was built in Week 1 (Days 1–7 of [the 3-week plan](3-week-plan.md)), what was checked, and what is still open. Updated as the week goes.

## Status

| Day | Topic | Status |
| --- | --- | --- |
| 1 | Setup, datasets, image ↔ tensor round trip | Done, except Kaggle |
| 2 | Metrics and JPEG/WebP baselines | Next |
| 3 | Validate the harness with CompressAI | Not started |
| 4 | Training crops and a plain autoencoder | Not started |
| 5 | Factorized prior and rate-distortion loss | Not started |
| 6 | Kaggle training workflow | Not started |
| 7 | Mean-scale hyperprior code, gate M1 | Not started |

## Day 1: setup and the image ↔ tensor round trip

### Environment

- Python virtual environment in `.venv` (gitignored), with the package installed in editable mode.
- PyTorch 2.14.1 built for CUDA 13.0, Pillow 13.0.0, NumPy 1.26.4, pytest 9.2.0.
- GPU: NVIDIA GeForce RTX 3050 A Laptop GPU. `torch.cuda.is_available()` returns `True`.
- Kaggle (account, phone verification, 2× T4 check) is still open. It is not needed until Day 4.

### Datasets

Both live under `data/`, which `.gitignore` excludes, so they never reach GitHub.

| Dataset | Role | Location | Size | Source |
| --- | --- | --- | --- | --- |
| Kodak | Test set: every result in the project is measured on it | `data/kodak/kodim01.png` … `kodim24.png` | 24 PNGs, 15 MB | https://r0k.us/graphics/kodak/ |
| DIV2K train HR | Training set: cut into 256×256 crops on Day 4 | `data/DIV2K_train_HR/0001.png` … `0800.png` | 800 PNGs, 3.3 GB | https://data.vision.ee.ethz.ch/cvl/DIV2K/ |

Notes:

- The Kodak site redirects http to https. A download without following redirects saves 24 empty files, so download over https (`curl -L`).
- Kodak images are 768×512, and some are portrait (512×768), so no code may assume one size.
- Kodak must never be used for training, or the results stop meaning anything.
- DIV2K is for academic and research use: keep the Kaggle crops dataset private.
- DIV2K validation HR (100 images) is not downloaded yet. It is planned as the source of the Day 6 validation crops.

### Image ↔ tensor conversion

Every image crosses this boundary twice: PNG → model input, and model output → PNG. Any error here would show up as a worse PSNR and be blamed on the model, so the conversion must be exact.

Code: [`latentzip/codec.py`](../latentzip/codec.py), first worked out in [`notebooks/01_image_roundtrip.ipynb`](../notebooks/01_image_roundtrip.ipynb).

- `load_image(path)`: open with Pillow, force RGB, convert to a uint8 array of shape (H, W, 3), permute to (3, H, W), add a batch dimension, convert to float32 and divide by 255. Result: (1, 3, H, W) in [0, 1].
- `tensor_to_image(tensor)`: the reverse. Drop the batch dimension, detach, move to CPU, clamp to [0, 1], multiply by 255, round, convert to uint8, permute to (H, W, 3), build an RGB image.

Ways this conversion can go wrong, and what guards each:

| Failure | Guard |
| --- | --- |
| Truncating 152.99 to 152 instead of rounding to 153 | `.round()` before the uint8 cast |
| Values slightly below 0 or above 1 wrap around in uint8 | `.clamp(0, 1)` |
| RGBA or grayscale PNGs give the wrong channel count | `.convert("RGB")` on load |
| `reshape` instead of `permute` scrambles pixels with no error | `permute` both ways; tests use a non-square size |
| Saving as JPEG changes pixels | Round trips save as PNG only |

### Tests

[`tests/test_roundtrip.py`](../tests/test_roundtrip.py), run by `pytest` locally and by CI on every push:

1. **Random image:** every uint8 value, in an odd non-square size (37×53), goes PNG → tensor → PNG and must match exactly.
2. **Rounding:** a 0–255 ramp, shifted by −0.0001 to look like decoder output, must convert back to the exact ramp.
3. **Kodak:** `kodim01.png` round-trips exactly and loads as (1, 3, 512, 768). Skipped when `data/kodak` is missing, as on GitHub CI.

Result: 4 passed, including the existing import test.

One finding from testing: in float32, `k / 255 * 255` comes back exact for all 256 values. So a plain round trip cannot catch a missing `.round()`. The bug only appears once a model's output sits near, not on, a multiple of 1/255, which is why test 2 exists. Removing `.round()` makes test 2 fail, and restoring it makes it pass.

### Commit

`69debab` on main: "Add exact image <-> tensor round trip (Day 1)".

### Still open from Day 1

- Kaggle account, phone verification, and a GPU notebook that prints `nvidia-smi` with 2× T4.
