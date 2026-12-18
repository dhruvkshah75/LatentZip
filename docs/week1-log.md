# Week 1 log

What was built in Week 1 (Days 1–7 of [the 3-week plan](3-week-plan.md)), what was checked, and what is still open. Updated as the week goes.

## Status

| Day | Topic | Status |
| --- | --- | --- |
| 1 | Setup, datasets, image ↔ tensor round trip | Done (Kaggle 2× T4 confirmed on Day 6) |
| 2 | Metrics and JPEG/WebP baselines | Done |
| 3 | Training crops (CompressAI check dropped) | Done (dataset `dhruvkshah75/div2k-latentzip-training`) |
| 4 | Plain autoencoder (g_a, g_s) | Done |
| 5 | GDN, factorized prior and rate-distortion loss | Done |
| 6 | Kaggle training workflow | Done; λ = 0.013 run: 0.583 bpp, 30.27 dB (val) |
| 7 | Mean-scale hyperprior code, gate M1 | Done; gate M1 passes (+1.90 dB over JPEG on Kodak) |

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

Code: [`latentzip/codec.py`](../latentzip/codec.py).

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

## Day 2: metrics and JPEG/WebP baselines

### Metrics

Code: [`latentzip/metrics.py`](../latentzip/metrics.py).

| Function | What it computes | Details that matter |
| --- | --- | --- |
| `bpp(num_bytes, height, width)` | bits / pixels | Pixels, not pixels × 3: raw 8-bit RGB is 24 bpp. Bytes are the real encoded file, headers included. |
| `psnr(x, y)` | −10·log10(MSE) for tensors in [0, 1] | MSE over all three RGB channels, computed in float64. Identical images return `inf`. |
| `ms_ssim(x, y)` | `pytorch_msssim.ms_ssim(..., data_range=1.0)` | Library defaults: 11×11 Gaussian window (σ 1.5), 5 scales. Each side must exceed 160 px, so it fails on small crops. |
| `bd_rate(rate_a, psnr_a, rate_t, psnr_t)` | Bjøntegaard-delta rate, percent | `bjontegaard` package, `method="cubic"`. Negative means the test codec needs fewer bits. Only the shared PSNR range counts. |

Conventions fixed today, which every later comparison must follow:

- A curve point is the mean of the 24 **per-image** PSNRs, not the PSNR of the mean MSE. CompressAI's published Kodak curves use this. (The Day 3 check against them was dropped from the plan; see Day 3.)
- Averaging per-image bpp equals total bits / total pixels here, because every Kodak image has 393,216 pixels.
- MS-SSIM is stored raw and shown in dB, −10·log10(1 − MS-SSIM), only on plots.

### Baselines

[`scripts/baselines.py`](../scripts/baselines.py) encodes all 24 Kodak images with Pillow JPEG and WebP at quality 5, 10, …, 95 (912 encodes), decodes each from its in-memory bytes, and averages bpp, PSNR and MS-SSIM per setting. It takes about 55 s on the laptop CPU.

```
.venv/bin/python scripts/baselines.py   # --kodak data/kodak --out results
```

Outputs, in `results/` (gitignored, regenerate with the command above):

- `baselines_kodak.csv`: columns `codec, quality, bpp, psnr, ms_ssim`, 38 rows.
- `baselines_kodak.png`: PSNR–bpp and MS-SSIM(dB)–bpp, both codecs on each chart.

Pillow defaults are kept on purpose: JPEG with 4:2:0 chroma subsampling and standard tables (`optimize=False`), WebP lossy with `method=4`. JPEG stops at 95 because Pillow advises against higher values.

Selected points (Kodak mean):

| Codec | Quality | bpp | PSNR (dB) | MS-SSIM |
| --- | --- | --- | --- | --- |
| JPEG | 5 | 0.221 | 23.85 | 0.8071 |
| JPEG | 50 | 0.906 | 32.17 | 0.9769 |
| JPEG | 95 | 3.392 | 40.56 | 0.9957 |
| WebP | 5 | 0.234 | 28.33 | 0.9257 |
| WebP | 50 | 0.722 | 33.24 | 0.9751 |
| WebP | 95 | 2.928 | 41.76 | 0.9960 |

**BD-rate (PSNR) of WebP vs JPEG: −35.38%.** For the same PSNR, WebP needs about 35% fewer bits. This meets the Day 2 "done when".

The `bjontegaard` package warns that the PSNR overlap is 68% (it wants 75%). JPEG reaches down to 23.9 dB while WebP never drops below 28.3 dB, so the low end of JPEG has no WebP partner. The number covers the shared 28.3–40.6 dB range and is valid. The warning is left visible, not silenced.

### Tests

[`tests/test_metrics.py`](../tests/test_metrics.py), known-answer checks that also run on CI (no Kodak needed):

1. Raw RGB is 24 bpp.
2. PSNR of identical images is `inf`, and a constant error of 0.1 gives exactly 20 dB. The 0.1 tensor is float64, because float32 0.1 is not exactly 0.1 and misses 20 dB by about 1e-6.
3. MS-SSIM of an image with itself is 1, and of a noisy copy is below 0.99. The test image is 192×256 to satisfy the 160 px rule.
4. BD-rate of a curve against itself is 0%, and against the same curve at 80% of the bits is −20%.

Result: 8 passed (4 new).

### Commit

`7076a3b` on main: "Add metrics and JPEG/WebP Kodak baselines (Day 2)".

## Day 3: training crops

Plan change: the CompressAI pretrained-model check was dropped. The measuring code is trusted on the Day 1–2 known-answer tests alone. Day 3 now makes the training crops.

### Script

[`scripts/make_crops.py`](../scripts/make_crops.py) cuts random 256×256 squares from every photo in a folder and saves them as PNG (lossless).

```
.venv/bin/python scripts/make_crops.py SRC OUT [--per-image 50] [--size 256] [--limit N] [--downsample] [--seed 0] [--workers 4]
```

- Names are `<photo>_<k>.png` (e.g. `0001_007.png`). Positions come from `random.Random(seed * 1_000_003 + photo_index)`, so a re-run makes the same crops with the same names, whatever order the workers finish in.
- Old `*.png` files in `OUT` are deleted first, so re-runs replace crops and never pile up.
- Photos smaller than the crop size are skipped. `--downsample` (halve with bicubic before cropping) exists but was not used.
- Photos are split across CPU worker processes. No GPU is needed.

Test: [`tests/test_make_crops.py`](../tests/test_make_crops.py) checks that each crop is an exact pixel window of its photo, that a too-small photo is skipped, and that a second run removes stale files and reproduces the same crops. Result: 9 passed (1 new).

### Local crops

`--limit 50 --per-image 8` on `data/DIV2K_train_HR` gives 400 crops, 42 MB (about 105 KB each), in `data/crops_local` (gitignored). It takes 2.5 s.

### Kaggle crops

Private Kaggle script [`dhruvkshah75/latentzip-make-crops`](https://www.kaggle.com/code/dhruvkshah75/latentzip-make-crops) embeds `make_crops.py` unchanged, runs it with `--per-image 50 --workers 4` into `/tmp/crops`, then packs the crops into **one** file, `/kaggle/working/crops.zip` (`ZIP_STORED`: PNG is already compressed), and asserts the zip holds every crop. GPU, TPU and internet are all off: GPU quota used is 0 s.

- Input: public dataset `soumikrakshit/div2k-high-resolution-images` (800 DIV2K train photos). It mounts at `/kaggle/input/datasets/soumikrakshit/div2k-high-resolution-images/DIV2K_train_HR/DIV2K_train_HR`. Note the `datasets/<owner>/` part, which is newer Kaggle's layout, so later scripts should search under `/kaggle/input` rather than hard-code a path.
- Output (version 2): `crops.zip`, 40,000 crops named `0001_000.png` … `0800_049.png`, 4.26 GB. Cropping took 295 s and zipping 24 s.
- Why one zip: version 1 wrote 40,000 loose PNGs. Kaggle took about 20–25 minutes to save them, and a dataset made from that output held only about 50 MB (about 500 crops). One file avoids that limit.
- Reading it later: Python's `zipfile` opens crops straight from the zip, so nothing needs unpacking.

Still to do by hand: delete the 50 MB dataset from version 1. Then, on the notebook's **Output** tab (version 2), choose **New Dataset**, keep it private, attach it to a fresh notebook, and check `crops.zip` appears under `/kaggle/input` at about 4.26 GB. That is the Day 3 "done when".

Monitoring commands (Kaggle CLI, `pip install kaggle` and a token in `~/.kaggle/kaggle.json`):

```
kaggle kernels status dhruvkshah75/latentzip-make-crops
kaggle kernels list --mine
kaggle kernels output dhruvkshah75/latentzip-make-crops -p /tmp/kaggle-log --file-pattern ".*\.log"
```

## Day 4: plain autoencoder (g_a and g_s)

### Model

Code: [`latentzip/models.py`](../latentzip/models.py). Sizes follow the "How it works" tab of the roadmap: N = 128, M = 192.

```
x (3, H, W) --g_a--> y (192, H/16, W/16) --round (STE)--> y_hat --g_s--> x_hat (3, H, W)
```

- `g_a`: four 5×5 stride-2 convolutions, 3 → 128 → 128 → 128 → 192, ReLU between, none after the last.
- `g_s`: four 5×5 stride-2 transposed convolutions (`output_padding=1`), 192 → 128 → 128 → 128 → 3, ReLU between, none after the last.
- `round_ste(y) = y + (round(y) − y).detach()`: integers going forward, identity gradient going back. Used in training and testing, so the decoder only sees integer latents.
- `pad_to(x, 64)`: replicate-pads bottom/right to a multiple of 64; `forward` crops `x_hat` back to the input size.
- ReLU stands in for GDN / IGDN (marked `shortcut:` in the code) until `layers.py` exists. Parameters: 2,887,363 (the roadmap's 2.98M for g_a + g_s includes the 6 GDN layers, 16,512 each).
- Loss is MSE only; no rate term yet.

### Training

[`scripts/train_ae.py`](../scripts/train_ae.py): Adam, lr 1e-4, batch 8, the 400 local crops, a 20-minute time budget on the RTX 3050 (about 3.5 s per epoch).

```
.venv/bin/python scripts/train_ae.py   # --crops data/crops_local --kodak data/kodak --minutes 20
```

Outputs (gitignored): `results/ae/epoch_NNN.png` (kodim23 after epochs 1–5 and every 25th), `results/ae_train.log`, `checkpoints/ae.pt`.

| Epoch | Train MSE | Train PSNR |
| --- | --- | --- |
| 1 | 0.0936 | 10.29 dB |
| 5 | 0.0199 | 17.01 dB |
| 341 (20 min) | 0.00145 | 28.40 dB |

**Kodak PSNR after 341 epochs: 27.83 dB** (mean of 24 per-image PSNRs, outputs rounded to 8 bits). Kodim23 goes from grey blobs at epoch 1 to visible edges at epoch 5 and a clear parrot by epoch 100, which meets the Day 4 "done when". At epoch 5 the colours are still grey; colour appears later.

This is not a compression result: y_hat is 192 × 32 × 48 values with no entropy model, so there is no bpp yet.

### Tests

[`tests/test_models.py`](../tests/test_models.py): output shape equals input shape on a 70×100 image (padding and crop), per-layer parameter counts match the roadmap table, and `round_ste` rounds forward with gradient 1 backward. Result: 12 passed (3 new).

### Commit

`edd54e1` on main: "Add plain autoencoder g_a/g_s with STE rounding (Day 4)".

## Day 5: GDN, factorized prior and rate-distortion loss

All four pieces from the plan are built and tested. The one-batch check passes: bpp falls from 4.05 to 0.68 in 50 steps.

### GDN and IGDN

Code: [`latentzip/layers.py`](../latentzip/layers.py). They replace the ReLUs in g_a and g_s.

```
GDN:  y_i = x_i / sqrt(beta_i + sum_j gamma_ij * x_j^2)
IGDN: y_i = x_i * sqrt(beta_i + sum_j gamma_ij * x_j^2)
```

- Why: channels at one spot share the patch's strength (contrast). Dividing it out makes them closer to independent, which the factorized entropy model assumes.
- The sum over channels is a 1×1 convolution of x² with weights gamma and bias beta.
- beta and gamma stay valid by squaring raw parameters: `beta = beta_raw² + 1e-6` (> 0), `gamma = gamma_raw²` (≥ 0). Otherwise the square root could see a negative number or 0 and give NaN.
- Starting values: beta ≈ 1, gamma = 0.1 on the diagonal and 1e-6 elsewhere. The 1e-6 (pedestal) keeps off-diagonal raw values non-zero, so their gradient (2 × raw) is non-zero and they can learn.
- 16,512 parameters per layer (128 × 128 + 128). g_a now has 1,493,312 and g_s 1,493,123, matching the roadmap's ≈ 1.49M each.
- A 1-minute run of `train_ae.py` with GDN reached 18.6 dB at epoch 5, against 17.0 dB with ReLU. Epochs take about 6 s instead of 3.5 s. The Day 4 ReLU checkpoint (`checkpoints/ae.pt`) no longer loads.

### Factorized entropy model

Code: [`latentzip/entropy.py`](../latentzip/entropy.py), class `FactorizedDensity` (Ballé et al. 2018, appendix 6.1).

- One learned CDF per channel, shared by every position. The probability of integer k is `CDF(k + ½) − CDF(k − ½)`: the probability the value rounds to k. Bits = −log2 p.
- Each CDF is a network 1 → 3 → 3 → 3 → 3 → 1 that can only rise from 0 to 1: weights through softplus (positive), a `tanh(a) · tanh(x)` bend per hidden layer (|tanh(a)| < 1 keeps it rising), and a final sigmoid.
- Training adds uniform noise in [−½, ½) instead of rounding: rounding has slope 0, so no gradient would reach g_a; `y + noise` has slope 1. Eval mode rounds for real.
- Tail precision: where both CDFs are close to 1, the difference is taken on the mirrored side (1 − CDF), so it does not round to 0 in float32.
- Likelihoods are floored at 1e-9 (at most about 30 bits per value), with the gradient kept through the floor.
- 58 parameters per channel (33 in H, 13 in b, 12 in a). The quantiles CompressAI adds for the range coder and aux loss are left for Day 6.

### FactorizedPrior

Code: [`latentzip/models.py`](../latentzip/models.py).

```
x -> pad -> g_a -> y -> entropy model -> y_hat -> g_s -> crop -> x_hat
                              -> likelihoods (one per value of y_hat)
```

- Returns `x_hat`, `y_hat` and `likelihoods`. 2,997,571 parameters (g_a + g_s + 192 × 58).
- Untrained, it rounds every latent value of kodim23 to 0 but still costs 4.05 bpp, because the starting curves are spread over about −10 to 10.
- `round_ste` and the Day 4 `Autoencoder` are kept: Day 7 uses straight-through rounding for the decoder input.

### Rate-distortion loss

Code: [`latentzip/loss.py`](../latentzip/loss.py).

```
loss = bpp + lambda * 255^2 * MSE        bpp = sum(-log2 likelihoods) / (B * H * W)
```

The 255² follows CompressAI, so the plan's lambda values (0.0067, 0.013, 0.025) mean the same as in published results.

### One-batch check

[`scripts/overfit_batch.py`](../scripts/overfit_batch.py): 8 fixed local crops, lambda 0.013, 500 steps on the RTX 3050.

```
.venv/bin/python scripts/overfit_batch.py   # --lr 1e-4 --lr-entropy 1e-2
```

| Step | Loss | bpp | PSNR |
| --- | --- | --- | --- |
| 0 | 110.42 | 4.053 | 9.00 dB |
| 50 | 15.09 | 0.682 | 17.68 dB |
| 100 | 10.46 | 0.423 | 19.26 dB |
| 500 | 5.49 | 0.373 | 22.18 dB |

Learning-rate findings, which Day 6's `train.py` should reuse:

- One learning rate of 1e-4 for everything: bpp only falls from 4.05 to 3.59 in 500 steps. The entropy curves move too slowly from their wide start.
- One learning rate of 1e-3: g_a / g_s diverge within 50 steps (PSNR −91 dB).
- 1e-4 for g_a / g_s and 1e-2 for the entropy model: bpp < 1 by step 50, as above.

### Tests

22 pass (10 new): [`tests/test_layers.py`](../tests/test_layers.py) (the worked contrast example, IGDN multiplies, parameter validity and gradients), [`tests/test_entropy.py`](../tests/test_entropy.py) (likelihoods sum to 1 over the integers, noise vs rounding, parameter count, learns a σ = 3 Gaussian to 3.637 bits against an entropy of 3.632), [`tests/test_models.py`](../tests/test_models.py) (network totals with GDN, FactorizedPrior shapes and rounding), [`tests/test_loss.py`](../tests/test_loss.py) (known-answer loss).

### Commits

- `6f80003`: GDN / IGDN in g_a and g_s.
- `b25e7fc`: factorized entropy model.
- `9e2b042`: FactorizedPrior, rate-distortion loss, one-batch check and this log.

## Day 6: Kaggle training workflow

Both "done when" checks pass: a T4 runs **6.4 steps/s** with AMP, and a run killed with SIGKILL and resumed continues its loss curve with no jump. The 4-hour λ = 0.013 run finished at 0.583 bpp and 30.27 dB on the held-out crops.

### Step vs epoch

- One **step**: one batch of 16 crops through the model and one optimiser update.
- One **epoch**: every training crop once, 39,800 / 16 = 2,487 steps. Training is counted in steps; the long run is 90,000 steps ≈ 36 epochs.

### Training script

[`scripts/train.py`](../scripts/train.py) trains `FactorizedPrior` with `loss = bpp + λ·255²·MSE`.

```
python scripts/train.py --crops /kaggle/input --out /kaggle/working/run --lmbda 0.013 --steps 90000 --max-hours 4.5
```

- **Validation:** crops are `<photo>_<k>.png`; every crop of the last 4 photos (0797–0800) is left out of training, and crop `_000` of each is scored every `--log-every` steps with rounded latents and 8-bit output, like a real decode.
- **AMP:** g_a / g_s convolutions run in float16 on CUDA. GDN's norm (`x²` overflows float16 above |x| = 256) and the whole entropy model (tiny likelihoods round to 0 in float16) are forced to float32 in `layers.py` and `entropy.py`. GradScaler, gradient clipping at norm 1.
- **Learning rates:** 1e-4 for g_a / g_s, 1e-2 for the entropy CDFs (Day 5 finding), both ×0.1 for the last 10% of steps.
- **Checkpoint:** `last.pt` (model, optimiser, scaler, step, args) every 30 minutes and on exit, written to a temp file then renamed. `--resume PATH` continues; rows of `log.csv` after the checkpoint's step are dropped so steps never repeat.
- **Outputs:** `log.csv` (step, train/val loss, bpp, PSNR, lr, steps/s, hours), `train_batch.png`, `val_NNNNNNN.png` (top: originals, bottom: decoded).
- Plan changes: command-line flags instead of a config file (the args are saved in every checkpoint). The quantiles and aux loss were dropped. They only serve the range coder and can be fitted from the trained CDFs in Week 2 without retraining.

### Kaggle runs

Notebooks clone the repo at a fixed commit (`1fe74eb`) with internet on, and read the crops dataset `dhruvkshah75/div2k-latentzip-training` (it mounts at `/kaggle/input/datasets/dhruvkshah75/div2k-latentzip-training`, 40,000 loose PNGs).

**Benchmark and kill/resume** ([`latentzip-day6-benchmark`](https://www.kaggle.com/code/dhruvkshah75/latentzip-day6-benchmark), version 1, 12 minutes):

| Run | Steps/s on a T4 | Steps in 4 h |
| --- | --- | --- |
| float32 | 3.8 | ≈ 55,000 |
| AMP | 6.4 | ≈ 92,000 |

AMP is 1.7× faster on the T4 (only 1.1× on the RTX 3050 laptop: 4.2 vs 3.8 steps/s). The learning curves are the same.

Kill/resume: the run checkpointed every minute and was killed after 5 minutes (`timeout -s KILL 300`, exit code 137) at about step 1,880. The last checkpoint was step 1,526. The resumed run logged train loss 4.85 and val PSNR 22.72 dB at step 1,550. Before the kill, step 1,550 had 4.69 and 22.63 dB. The run went on to val PSNR 24.7 dB at step 3,400. The plot (`resume_curve.png` in the output) shows no jump at the kill line.

After 3,400 steps: bpp ≈ 0.6 (train and val), val PSNR 24.7 dB. The bpp settles within about 200 steps; after that the gains come from PSNR.

**Long run** ([`latentzip-factorized-l0013`](https://www.kaggle.com/code/dhruvkshah75/latentzip-factorized-l0013), version 1): λ = 0.013, batch 16, 90,000 steps, LR drop at 81,000, `--max-hours 4.5`. Finished all 90,000 steps (≈ 36 epochs) in 4.21 h at 6.3–6.4 steps/s.

| Step | Val bpp | Val PSNR |
| --- | --- | --- |
| 1,000 | 0.607 | 21.75 dB |
| 10,000 | 0.724 | 28.29 dB |
| 30,000 | 0.626 | 29.53 dB |
| 60,000 | 0.593 | 29.88 dB |
| 81,000 (LR ×0.1) | 0.582 | 30.14 dB |
| **90,000** | **0.583** | **30.27 dB** |

- bpp first rises to ≈ 0.72 around step 12,000, then falls steadily as the entropy model catches up; PSNR keeps climbing the whole run.
- The LR drop adds ≈ 0.1–0.15 dB. Train and val curves overlap, so no overfitting; bpp is smooth, so `--lr-entropy 1e-3` is not needed.
- These are 4 DIV2K validation crops, not Kodak; the Kodak comparison is Day 7.
- Weights: `checkpoints/factorized_lambda0.013.pt` (gitignored; copy of `last.pt`). Full output in `runs/factorized_l0013/`. Load with `FactorizedPrior().load_state_dict(torch.load(path, weights_only=False)["model"])`.

### Try it on any image

[`notebooks/try_factorized_prior.ipynb`](../notebooks/try_factorized_prior.ipynb): set `IMAGE_PATH`, run all. It shows the input, the encoded `y` size, the decoded image, and the raw / original / compressed sizes. (Trimmed on Day 7: the first two notebooks were removed, and this one cut to that single task.) A first look on Kodak (estimated bits, the formal evaluation is Day 7): **0.534 bpp, 31.29 dB** averaged over the 24 images; kodim23 is 0.349 bpp at 34.94 dB, against JPEG 32.16 dB and WebP 35.27 dB at the same size.

### Tests

24 pass (2 new, [`tests/test_train.py`](../tests/test_train.py)): the split holds out whole photos, and a run whose checkpoint is set back to step 2 resumes and logs steps 1–6 once each.

### Commits

- `1fe74eb`: `train.py`, float32 guards for GDN and the entropy model, tests.

## Day 7: Kodak check (gate M1) and the hyperprior

Two results. The Day 6 model beats JPEG on Kodak by **1.90 dB at the same file size**, so gate M1 passes. And the hyperprior is built: on one batch it reaches the same quality as the factorized model with about **10% fewer bits**.

### Gate M1: the trained model on Kodak

[`scripts/evaluate.py`](../scripts/evaluate.py) runs a checkpoint on all 24 Kodak images and compares it to JPEG at the same bpp.

```
.venv/bin/python scripts/evaluate.py checkpoints/factorized_lambda0.013.pt
```

| | bpp | PSNR | MS-SSIM |
| --- | --- | --- | --- |
| **Factorized, λ = 0.013, 90k steps** | **0.534** | **31.29 dB** | **0.973** |
| JPEG at the same bpp | 0.534 | 29.39 dB | |
| WebP at the same bpp | 0.534 | ≈ 31.6 dB | |

- We beat JPEG by 1.90 dB. JPEG needs about 0.77 bpp to reach 31.29 dB, so we use about 30% fewer bits.
- WebP is still about 0.35 dB ahead. That is normal for a factorized model; the hyperprior is meant to close the gap.
- The bpp is **estimated** from the model's probabilities. Real file sizes come once the range coder exists (Week 2).
- The output is rounded to 8 bits, like a saved PNG. The script appends one row to `results/learned_kodak.csv` (gitignored).
- Ran on the CPU: other programs were using the laptop GPU's memory.

### Why a hyperprior

The file pays −log₂ p bits for every value it stores. The factorized model has **one probability curve per channel**, shared by every position in every image.

Picture one channel that is about 0 in a flat sky and about ±20 in grass. Its single curve must be wide enough for the grass. So every sky value is coded with a wide curve and costs more than it should.

The hyperprior fixes this: it first sends a short **hint** that says, for each value of y, where it probably sits (the mean μ) and how spread out it is (the scale σ). Each value then gets its own narrow curve. Easy-to-predict values cost almost nothing.

### How it works

Two small new networks: **h_a** turns y into the hint z, and **h_s** turns the hint back into μ and σ.

**Encoding:**

1. `x → g_a → y` (as before)
2. `y → h_a → z → round → ẑ`. Store ẑ first, using the Day 5 factorized density.
3. `ẑ → h_s → μ, σ` for every value of y.
4. Store `k = round(y − μ)` using a Gaussian curve with that σ.

**Decoding:**

1. Read ẑ (it needs nothing else).
2. `ẑ → h_s → μ, σ`. These are the same numbers the encoder had.
3. Read k with those curves, then `ŷ = k + μ`.
4. `ŷ → g_s → x̂` (as before).

The rule behind this order: **the decoder can only use what it has already decoded.** It needs σ to read y, so σ must come from something sent earlier, which is ẑ.

**Why the name:** the probability model of y is called its *prior*. Here that prior's settings (μ, σ) come from z, and z has its own probability model. A prior for the prior's settings is called a *hyperprior*.

### Sizes

For a 256×256 crop: y is 192 × 16 × 16, z is 128 × 4 × 4. The hint is small.

| Part | Parameters |
| --- | --- |
| g_a (encoder) | 1,493,312 |
| g_s (decoder) | 1,493,123 |
| h_a (makes the hint) | 1,040,768 |
| h_s (reads the hint) | 2,992,992 |
| density for z | 7,424 |
| **Total** | **7,027,619** (factorized model: 2,997,571) |

### One-batch check

8 crops, λ = 0.013, 1,000 steps on the laptop GPU (`scripts/overfit_batch.py --model hyperprior --steps 1000`). The loss falls steadily for both models.

| Model | Step | bpp | PSNR |
| --- | --- | --- | --- |
| Factorized | 800 | 0.427 | 23.35 dB |
| **Hyperprior** | **1,000** | **0.387** | **23.48 dB** |

- About the same quality with about 10% fewer bits.
- Where the bits go (eval mode, after 1,000 steps): y 0.168 bpp, z 0.023 bpp. The hint takes about 12% of the file and saves more than that.
- Early on the hyperprior learns more slowly (total loss 4.18 vs 3.63 at step 1,000). The real comparison is the long Kaggle run on Day 8.

### Code

- [`latentzip/entropy.py`](../latentzip/entropy.py): `GaussianConditional` gives each value the probability of its integer under N(μ, σ). σ never goes below 0.11 (`LowerBound`, which still lets a stuck σ climb back up). `SCALE_TABLE` holds 64 fixed σ values from 0.11 to 256; the C++ coder will need one table per σ, so each σ is rounded up to the nearest entry (`scale_index`, used on Day 10).
- [`latentzip/models.py`](../latentzip/models.py): `MeanScaleHyperprior`. In training, the bit count uses y plus noise (smooth), while g_s gets the rounded `round(y − μ) + μ`, so the decoder trains on exactly what it will see.
- [`latentzip/loss.py`](../latentzip/loss.py): the rate adds the bits of y and z.
- `scripts/train.py` and `scripts/overfit_batch.py` take `--model factorized` (default) or `--model hyperprior`.

### Tests

29 pass (5 new): Gaussian probabilities add up to 1 over the integers; `LowerBound` lets σ go up but not down at the floor; `scale_index` picks the right table entry; the hyperprior's shapes, parameter count and that every parameter gets a gradient; the loss counts both y and z bits.

### Commits

- `0d9220b`: hyperprior code and tests.
- `cb0898d`: `evaluate.py`, gate M1.
- `e04fe13`, `ff052c1`, `5b00352`: notebooks trimmed to one, `try_factorized_prior.ipynb`.

### Still open going into Day 8

- Launch the two hyperprior runs on Kaggle (λ = 0.025 and λ = 0.0067), and re-run `evaluate.py` on them.
- Record the parameter counts above in the roadmap's "How it works" tab.
- Known risk for Week 2: the encoder and decoder must get exactly the same σ from h_s. A tiny floating-point difference between machines could pick a different table and break the decode.
