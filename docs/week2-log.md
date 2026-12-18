# Week 2 log

What was built in Week 2 (Days 8–14 of [the 3-week plan](3-week-plan.md)), what was checked, and what is still open. Updated as the week goes.

## Status

| Day | Topic | Status |
| --- | --- | --- |
| 8 | Launch the hyperprior anchor runs; Huffman warm-up | Done; both anchors trained (200k steps, 8.5 h); on Kodak +1.3 to +1.6 dB over WebP |
| 9 | Range coder with a static table | Done; 1M skewed symbols round-trip, 0.02% over entropy |
| 10 | Per-symbol tables, Gaussian CDFs, escape | Done; 1M values with random tables round-trip, escapes included |
| 13 (early) | Fine-tune λ = 0.013 and 0.0035 | Fine-tunes done; all 4 levels beat JPEG and WebP on Kodak (estimated bits). Bit-exact latent test open |

## Day 8: launch the anchor runs

Two from-scratch mean-scale hyperprior runs share one Kaggle session, one process per T4. Session 1 of the plan's two 12-hour sessions; session 2 resumes them on Day 10.

### Kaggle run

[`latentzip-hyperprior-anchors`](https://www.kaggle.com/code/dhruvkshah75/latentzip-hyperprior-anchors), version 1, T4 ×2, internet on, dataset `dhruvkshah75/div2k-latentzip-training`. The notebook clones the repo at `eb80d44` and checks that it sees 2 GPUs.

| Run | GPU | λ | Output |
| --- | --- | --- | --- |
| `l0025` | 0 | 0.025 | `/kaggle/working/l0025/` |
| `l0067` | 1 | 0.0067 | `/kaggle/working/l0067/` |

Each run is started with `CUDA_VISIBLE_DEVICES` set to its GPU:

```
python scripts/train.py --model hyperprior --crops /kaggle/input --out /kaggle/working/l0025 \
    --lmbda 0.025 --steps 200000 --max-hours 11.2 --log-every 250 --image-every 10000 --workers 3
```

- **Settings:** LR 1e-4 for g_a / g_s / h_a / h_s, 1e-2 for the z density, batch 16, 256×256 crops, AMP, gradient clipping at 1. Same `train.py` as Day 6; it already takes `--model hyperprior`, so no code changed.
- **Length:** each process saves and stops after 11.2 h, so the notebook finishes inside Kaggle's 12 h limit and its output is kept. `last.pt` is also written every 30 minutes.
- **Steps:** `--steps 200000` only sets where the LR drops (step 180,000, in session 2). It assumes ≈ 5.5 steps/s per T4 (the factorized model did 6.4; the hyper networks only run on the 16×16 latents). On Day 10, set `--steps` from the speed this session measured.
- **Outputs per run:** `log.csv`, `stdout.txt`, `train_batch.png`, `val_NNNNNNN.png`, `last.pt`. The notebook also saves `curves.png` (train and val loss, bpp, PSNR for both runs).
- **GPU quota:** 4.4 h of 30 h used before launch; this session takes ≈ 11.5 h. Quota resets 19 Dec.

### Checks so far

- Laptop CPU smoke test: 20 hyperprior steps at λ = 0.025 run, log and save a checkpoint (the laptop GPU was full with other programs).
- The Kaggle session was still running after 5 minutes, so the clone and the 2-GPU check passed.
- Kaggle's API shows no output until the session ends, so falling bpp and rising val PSNR are not yet confirmed.

### Result: both anchors finished in one session

The hyperprior ran at **6.7 steps/s** per T4, the same as the factorized model, not the 5.5 I estimated. So both runs reached all 200,000 steps (LR ×0.1 at 180,000) in **8.5 h** and the session ended early. No second session is needed.

| Step | λ = 0.025 val bpp | val PSNR | λ = 0.0067 val bpp | val PSNR |
| --- | --- | --- | --- | --- |
| 1,000 | 0.720 | 21.89 dB | 0.408 | 22.05 dB |
| 10,000 | 0.985 | 28.83 dB | 0.484 | 27.76 dB |
| 30,000 | 0.936 | 31.49 dB | 0.477 | 29.28 dB |
| 100,000 | 0.866 | 32.71 dB | 0.441 | 30.00 dB |
| 180,000 (LR ×0.1) | 0.847 | 33.12 dB | 0.438 | 30.43 dB |
| **200,000** | **0.849** | **33.29 dB** | **0.439** | **30.55 dB** |

- Done-when check passes: after the first rise (as on Day 6), bpp falls and val PSNR climbs the whole run. Train and val curves stay together, so no overfitting.
- On the same 4 validation crops, the Day 6 factorized model (λ = 0.013) had 0.583 bpp, 30.27 dB. The λ = 0.0067 hyperprior beats that quality with about 25% fewer bits. Kodak numbers come from `evaluate.py`.
- The LR drop adds ≈ 0.15–0.2 dB.
- GPU quota: ≈ 8.6 h used by this session.

### Weights

| File | Size |
| --- | --- |
| `checkpoints/hyperprior_q4_lambda0.025.pt` | 84.4 MB |
| `checkpoints/hyperprior_q2_lambda0.0067.pt` | 84.4 MB |

- Each is a copy of the run's `last.pt` (gitignored): model weights, Adam state, AMP scaler, step and args. The weights alone are 28.1 MB (7,027,619 float32 parameters); Adam's two moment buffers per parameter make up the rest.
- Full outputs (logs, `val_*.png`, `curves.png`) in `runs/hyperprior_anchors_s1/` (198 MB).
- Load with `MeanScaleHyperprior().load_state_dict(torch.load(path, weights_only=False)["model"])`.

### Kodak evaluation

`scripts/evaluate.py` on all 24 Kodak images (estimated bits, 8-bit output, run on the laptop GPU). JPEG and WebP at the same bpp are read off their Kodak curves in `results/baselines_kodak.csv`.

```
.venv/bin/python scripts/evaluate.py checkpoints/hyperprior_q2_lambda0.0067.pt
.venv/bin/python scripts/evaluate.py checkpoints/hyperprior_q4_lambda0.025.pt
```

| Model | bpp | PSNR | MS-SSIM | JPEG, same bpp | WebP, same bpp |
| --- | --- | --- | --- | --- | --- |
| **Hyperprior, λ = 0.0067** | **0.377** | **31.67 dB** | 0.967 | 27.44 dB (+4.23) | 30.08 dB (+1.59) |
| **Hyperprior, λ = 0.025** | **0.756** | **34.79 dB** | 0.985 | 31.21 dB (+3.57) | 33.50 dB (+1.29) |
| Factorized, λ = 0.013 (Day 7) | 0.534 | 31.29 dB | 0.973 | 29.39 dB (+1.90) | ≈ 31.6 dB (−0.35) |

Bits needed for the same PSNR:

| Quality | Hyperprior | JPEG | WebP |
| --- | --- | --- | --- |
| 31.67 dB | 0.377 bpp | 0.826 bpp (54% fewer bits with ours) | 0.538 bpp (30% fewer) |
| 34.79 dB | 0.756 bpp | 1.431 bpp (47% fewer) | 0.949 bpp (20% fewer) |

- The hyperprior now beats WebP at both points; the factorized model was 0.35 dB behind it.
- Against the factorized model: λ = 0.0067 gives 0.4 dB more with 29% fewer bits.
- MS-SSIM of λ = 0.0067 (0.967) is a bit below the factorized model's (0.973) because it spends 29% fewer bits; it is not tuned for MS-SSIM.
- Still estimated bits. Real file sizes come with the range coder (Day 12).

### Still open

- Huffman warm-up skipped: the range coder (Day 9) replaces it.
- Day 13 fine-tunes can start now: λ = 0.013 from the 0.025 weights, λ = 0.0035 from the 0.0067 weights.

## Day 9: range coder with a static table

Done while the anchor runs train. Both checks pass: 1 million symbols decode exactly, and the file is **0.02% larger than the entropy** of the table (target: within 1%).

### What it does, in short

The coder keeps one interval, `[low, low + range)`. Each symbol shrinks it to that symbol's slice: a symbol with probability p keeps a fraction p of the width. Likely symbols barely shrink it, rare ones shrink it a lot. Once the leading byte of `low` can no longer change, that byte is written out and the interval is scaled up by 256 (renormalisation). So the output grows by about −log₂ p bits per symbol, which is the entropy. The decoder runs the same steps: it looks at which slice the bytes fall into, which gives the symbol, then shrinks its interval the same way.

There is no neural network in it: it only needs, for each symbol, its slice `(cum_lo, freq)` of a table that adds up to `total`. On Day 10 those tables come from the hyperprior's Gaussians.

### Code

- [`coder/range_coder.h`](../coder/range_coder.h), [`coder/range_coder.cpp`](../coder/range_coder.cpp): `RangeEncoder::encode(cum_lo, freq, total)` and `finish()` (returns the bytes); `RangeDecoder::target(total)` (where the bytes point, to look the symbol up) then `decode(cum_lo, freq)`.
- 32-bit `range`, byte-wise renormalisation when `range < 2²⁴`. `total` ≤ 2¹⁶ and every `freq` ≥ 1, so each slice is at least 256 wide.
- Carries: adding to `low` can overflow into bytes that look finished. `low` is kept in 64 bits, and the last byte plus any 0xFF bytes after it are held back until a carry can no longer reach them (the scheme LZMA uses). The decoder needs no carry handling.
- Cost of integer division: `range / total` rounds down, so a little of the interval is never used. Here that is 0.02%.

### Test

[`coder/test_range_coder.cpp`](../coder/test_range_coder.cpp), also run by `pytest` through [`tests/test_range_coder.py`](../tests/test_range_coder.py) (compiles with `-Wall -Werror`):

```
g++ -O2 -std=c++17 coder/range_coder.cpp coder/test_range_coder.cpp -o build/test_range_coder && build/test_range_coder
```

| Case | Symbols | Bytes | Entropy (bytes) | Size / entropy |
| --- | --- | --- | --- | --- |
| **Skewed, 32 symbols, total 2¹⁶** | **1,000,000** | **369,581** | **369,511** | **1.0002** |
| Extreme, 65535 : 1 (long carry chains) | 1,000,000 | 42 | 33 | 1.26 (5-byte flush dominates) |
| Uniform, 256 symbols | 100,000 | 100,005 | 100,000 | 1.0001 |
| One symbol | 1 | 5 | 0 | (flush only) |

- All cases decode exactly. The whole test takes 0.06 s.
- A copy with the carry dropped fails 3 of the 4 cases, so the test does catch carry bugs.
- 30 Python tests pass (1 new).

### Still open

- Huffman warm-up (Day 8) skipped: the range coder replaces it.
- Day 10: one table per symbol (table index), the 64 Gaussian CDF tables from the scale table, and an escape for out-of-range values.

## Day 10: one table per value, Gaussian CDF tables, escape

Done when check passes: 1 million values, each with a random one of 64 tables, decode exactly, including 46,519 values outside their table (up to the int32 extremes).

### First: the fine-tunes (Day 13, started early)

The anchors finished early, so the two fine-tunes run while Day 10 is built.

- New flag `--init PATH` in [`scripts/train.py`](../scripts/train.py): loads only the model weights from another run, then starts at step 0 with a fresh Adam. (`--resume` would also load step 200,000 and stop at once.) Test: weights equal the anchor's, step 0, empty optimiser state.
- [`latentzip-hyperprior-finetunes`](https://www.kaggle.com/code/dhruvkshah75/latentzip-hyperprior-finetunes), version 1, T4 ×2, repo at `8f43b6d`. Inputs: the crops dataset and the output of `latentzip-hyperprior-anchors`.

| Run | GPU | λ | Starts from |
| --- | --- | --- | --- |
| `l0013` | 0 | 0.013 | λ = 0.025 anchor |
| `l0035` | 1 | 0.0035 | λ = 0.0067 anchor |

- 140,000 steps each (≈ 5.8 h at 6.7 steps/s), LR 1e-4 / 1e-2, ×0.1 at step 126,000, `--max-hours 11.2` as a safety cap.
- `--crops` points at the crops folder only: `/kaggle/input` now also holds the anchors' output, whose PNGs must not end up as training data.
- Running after 10 minutes, so the notebook found the anchors and the crops.

### Coder: a table index per value

- [`coder/range_coder.h`](../coder/range_coder.h): `CdfTable {cdf, offset}`, and `encode_with_tables(values, indexes, tables) -> bytes` / `decode_with_tables(bytes, indexes, tables) -> values`. Value i uses `tables[indexes[i]]`. This is the interface the Day 11 Python bindings will expose.
- A table codes `offset .. offset + n − 1` plus one **escape** slot. `cdf` has n + 2 entries, from 0 up to the total.
- **Escape:** a value outside the table is coded as the escape slot, then its distance d from the table (odd: below, even: above) in a **bypass code**: the bit length of d + 1 as one of 64 equally likely symbols, then its bits, 16 at a time, each chunk equally likely. Costs 6 + log₂(d + 1) bits; no table needed, so any int32 can be stored.

### The 64 Gaussian tables

`gaussian_tables()` in [`latentzip/entropy.py`](../latentzip/entropy.py) returns `(cdfs, offsets)`, one table per `SCALE_TABLE` σ, for k = round(y − μ):

1. Range k = −r … r with r = ⌈6.1 σ⌉: everything but 10⁻⁹ of N(0, σ). From 4 slots (σ = 0.11) to 3,132 (σ = 256).
2. p(k) = Φ((k + ½)/σ) − Φ((k − ½)/σ), in float64; the escape slot gets what is left (≈ 10⁻⁹).
3. Counts: 1 for every slot, the rest of 2¹⁶ shared out by probability (rounded), leftovers to k = 0.
4. Stored as running totals (the CDF). Built from fixed numbers, so the integers are the same on every machine.

Cost of 16-bit counts against the exact Gaussian:

| σ | Slots | Entropy (bits / value) | Extra bits / value |
| --- | --- | --- | --- |
| 0.11 | 4 | 0.0001 | 0.00005 |
| 1.29 | 18 | 2.449 | 0.0001 (0.006%) |
| 5.64 | 72 | 4.546 | 0.0005 (0.011%) |
| 27.9 | 344 | 6.852 | 0.0027 (0.039%) |
| 256 | 3,132 | 10.047 | 0.031 (0.31%) |

- The first version (round down after reserving 1 per slot) lost 0.045 bits at σ = 256. Plain rounding with a minimum of 1 failed: for wide σ, thousands of tail slots bumped to 1 overran the total by up to 1,300 counts.
- Large σ are rare in practice, so the average loss on real images should be far below 0.3%. Day 12 measures it.

### Tests

- [`coder/test_range_coder.cpp`](../coder/test_range_coder.cpp): 64 random tables (1–300 slots), 1,000,000 values with random table indexes, about 4.7% escaped (just outside, ±10⁶ away, and INT32_MIN / INT32_MAX). Round trip exact, 617,142 bytes, 0.14 s for the whole test binary.
- A copy whose bypass decoder reads 15-bit chunks instead of 16 fails it, so the test catches escape bugs.
- `tests/test_entropy.py`: every table sums to 2¹⁶, every slot ≥ 1, values match the offsets, the loss is under 0.035 bits per value, and two builds give identical tables.
- 32 Python tests pass (2 new).

### Still open

- Day 11: pybind11 bindings so Python can call `encode_with_tables` / `decode_with_tables` with these tables.
- z still needs its tables (one per channel, from the learned factorized CDFs); Day 12.

## Day 13 (early): fine-tune results

Both fine-tunes finished all 140,000 steps: λ = 0.013 in 5.7 h (7.0 steps/s), λ = 0.0035 in 6.3 h (6.2 steps/s). All four quality levels now exist.

### Kodak, all four levels

`scripts/evaluate.py` on 24 images, **estimated** bits. "Bits saved" is against the bpp JPEG or WebP needs for the same PSNR, read off their average Kodak curves.

| λ | bpp | PSNR | MS-SSIM | vs JPEG, same bpp | vs WebP, same bpp | Bits saved vs JPEG | vs WebP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **0.0035** (new) | 0.255 | 30.28 dB | 0.952 | +5.52 dB | +1.68 dB | 60% | 35% |
| 0.0067 | 0.377 | 31.67 dB | 0.967 | +4.23 dB | +1.59 dB | 54% | 30% |
| **0.013** (new) | 0.544 | 33.45 dB | 0.978 | +3.97 dB | +1.72 dB | 52% | 27% |
| 0.025 | 0.756 | 34.79 dB | 0.985 | +3.57 dB | +1.29 dB | 47% | 20% |

- bpp, PSNR and MS-SSIM all rise with λ, as they should.
- At the same λ = 0.013, the hyperprior has 2.16 dB more than the factorized model (0.534 bpp, 31.29 dB) for 0.01 bpp more. Not a pure architecture comparison: it also had more training (200k anchor steps + 140k, against 90k).

### Most of the fine-tune happened early

| Step | λ = 0.013 val bpp | val PSNR | λ = 0.0035 val bpp | val PSNR |
| --- | --- | --- | --- | --- |
| 250 | 0.690 | 32.21 dB | 0.326 | 29.27 dB |
| 10,000 | 0.643 | 31.99 dB | 0.308 | 29.12 dB |
| 60,000 | 0.634 | 32.01 dB | 0.302 | 29.12 dB |
| 140,000 | 0.632 | 32.19 dB | 0.305 | 29.27 dB |

After 10,000 steps the curves are nearly flat. A future fine-tune (the λ = 0.0483 stretch) probably needs far fewer than 140,000 steps.

### Files

- `checkpoints/hyperprior_q3_lambda0.013.pt`, `checkpoints/hyperprior_q1_lambda0.0035.pt`: 84.4 MB each (28.1 MB of weights, the rest is Adam state). Full output in `runs/hyperprior_finetunes/` (188 MB). All gitignored.

Weights were renamed on 19 Dec so the name says the quality level and λ: `hyperprior_q1_lambda0.0035.pt` (smallest file), `q2_lambda0.0067`, `q3_lambda0.013`, `q4_lambda0.025` (best quality), and `factorized_lambda0.013.pt`. The Kaggle and `runs/` folders keep their old names (`l0035`, `l0067`, `l0013`, `l0025`). `-q 1` to `-q 4` can use the same numbers in the CLI.

### Notebook

[`notebooks/try_hyperprior.ipynb`](../notebooks/try_hyperprior.ipynb): set `IMAGE_PATH` and `QUALITY` (1–4), Run All. Shows the original next to the decoded image, then sizes, bpp, PSNR and MS-SSIM (estimated size). On kodim23 it goes from 6.1 KB, 33.68 dB (quality 1) to 18.0 KB, 37.82 dB (quality 4).

### Still open

- The rest of Day 13: decoded latents equal encoded latents bit for bit on all 24 Kodak images. Needs real files first (Days 11–12).
