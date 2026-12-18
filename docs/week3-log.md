# Week 3 log

What was built in Week 3 (Days 11–20 of [the 3-week plan](3-week-plan.md), in the order of [the finish plan](finish-plan.md)), what was measured, and what is still open. All of it was done on 19 December 2026. The networks and the four checkpoints did not change.

## Status

| Plan day | Topic | Status |
| --- | --- | --- |
| 11 | Python bindings for the range coder | Done; 1,000 random round trips, escapes and int32 extremes included |
| 12 | Tables for z, `.lz` files | Done; real size within 0.32–0.53% of the estimate (target: 2%) |
| 13, 16 | Bit-exact and cross-device test | Done; **96 of 96** files identical in all three checks |
| 14, 19 | Real rate–distortion results | Done; BD-rate −53.0% vs JPEG, −28.3% vs WebP (PSNR) |
| 15 | Weights and command-line tool | Done; round trip works in a fresh environment. [Release v0.1.0](https://github.com/dhruvkshah75/LatentZip/releases/tag/v0.1.0) published |
| 17 | Web demo | Done; live server, static gallery, Docker |
| 18 | Speed benchmark | Done; 61 / 64 ms on the laptop GPU, 363 / 559 ms on the CPU |
| 20 | README, wiki, CI | Done |

## Day 11: Python bindings

- [`coder/bindings.cpp`](../coder/bindings.cpp) builds the module `latentzip._coder` with one class, `Tables(cdfs, offsets)`, and its methods `encode(values, indexes) -> bytes` and `decode(data, indexes) -> int32 array`. The tables are built once per model and reused. The GIL is released while coding.
- The constructor refuses a malformed table (one that does not rise from 0, or ends above 2¹⁶). Inside the coder, such a table would divide by zero.
- `setup.py` compiles it during `pip install`. It also works in a clean environment with CPU-only PyTorch.
- Tests: 1,000 round trips with random tables and indexes, about half the values outside their table; the 64 Gaussian tables with 200,000 values, size within 1% of their entropy; bad input raises.

## Day 12: tables for z and real files

### Tables for z

`factorized_tables(density)` in [`latentzip/entropy.py`](../latentzip/entropy.py) makes one table per channel of z. It evaluates the learned curve in float64 over −512 … 512 (wider if needed), keeps the smallest run of integers that holds all but 10⁻⁹ of the mass, and turns it into counts with the code `gaussian_tables()` already used, now shared as `integer_cdf()`. The loss against the float curve is under 0.01 bits per value.

They come from learned weights through `tanh` and `softplus`, so another machine could round one count differently. They are therefore built once, by `scripts/export_weights.py`, and stored in the weights file.

### The file

[`latentzip/codec.py`](../latentzip/codec.py): 26 bytes of header (signature, version, quality, size, two stream lengths, CRC-32), then z, then y. The checksum covers the header too, not only the payload as first planned: otherwise a flipped bit in the height would decode to a wrong image without an error. A test flips every byte of a file in turn, and each one is caught.

| Quality | Real size over estimate, all 24 images | Best and worst image |
| --- | --- | --- |
| 1 | +0.32% | −0.01% to +0.82% |
| 2 | +0.39% | +0.09% to +0.76% |
| 3 | +0.38% | +0.17% to +0.66% |
| 4 | +0.53% | +0.34% to +0.77% |

The hint z takes 3.6% to 5.6% of a file.

## Days 13 and 16: determinism

The plan was to run h_s on the CPU in **float32** on both sides. Before fixing the format, I checked how stable that is when the CPU itself changes. Stand-in for another CPU: the same computation with PyTorch's plain kernels instead of Intel's oneDNN. Six Kodak images, 1.77 million table indexes per quality:

| | q1 | q2 | q3 | q4 |
| --- | --- | --- | --- | --- |
| float32: indexes that change | 47 | 27 | 19 | 6 |
| float64: indexes that change | 0 | 0 | 0 | 0 |
| **float32: files that break (of 24)** | **23** | **23** | **21** | **20** |

The number of threads made no difference. So float32 on the CPU passes a test on one machine, and would have failed for almost every file sent to a different one. **h_s now runs on the CPU in float64**, which costs about 40 ms more per image.

`SCALE_TABLE` had a smaller version of the same problem: it was built with float32 `exp`, whose last bit can depend on the CPU. It is now computed in float64 and then rounded.

[`scripts/check_determinism.py`](../scripts/check_determinism.py), 24 images × 4 qualities, comparing z_hat, k and all table indexes:

| Check | Identical |
| --- | --- |
| Encode and decode on the CPU | 96 of 96 |
| Encode with the networks on the RTX 3050, decode on the CPU | 96 of 96 |
| The same GPU files, decoded on one thread without oneDNN | 96 of 96 |

A second machine, after publishing: the online demo's 96 files were written by a GitHub server with an AMD EPYC 9V74. On the Intel laptop all 96 decode to the same picture (largest pixel difference 1), and compressing the same photos on its CPU gives byte-identical files.

## Day 15: weights and command-line tool

- `scripts/export_weights.py` writes `release/latentzip_q1.pt` to `q4.pt`: 84.4 MB of checkpoint become 28.1 MB (weights, config, λ and the z tables).
- `latentzip/weights.py` looks in `checkpoints/`, `release/` and `~/.cache/latentzip/`, then downloads from the GitHub release. A download is renamed only when complete.
- `latentzip compress | decompress | eval`. If the GPU runs out of memory, the network that did not fit runs on the CPU. Tested with an 8.7-megapixel photo on 4 GB.
- Checked in a fresh environment: `pip install` from the repository, one command each way.

## Days 14 and 19: results on real files

`python scripts/evaluate.py --all` writes every table and figure. It takes 17 seconds on the laptop GPU when the JPEG and WebP curves exist.

| Quality | λ | bpp (real) | bpp (estimated) | PSNR | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.0035 | 0.256 | 0.255 | 30.28 dB | 0.9520 |
| 2 | 0.0067 | 0.379 | 0.377 | 31.68 dB | 0.9672 |
| 3 | 0.013 | 0.546 | 0.544 | 33.45 dB | 0.9782 |
| 4 | 0.025 | 0.760 | 0.756 | 34.79 dB | 0.9852 |

| BD-rate | PSNR | MS-SSIM |
| --- | --- | --- |
| against JPEG | −53.0% | −45.4% |
| against WebP | −28.3% | −32.2% |

- The estimates from Week 2 hold: the same numbers, plus half a percent.
- BD-rate for MS-SSIM uses the decibel scale. Cubic, PCHIP and Akima fits agree to within half a percentage point.
- The old mode is now `evaluate.py --estimated CHECKPOINT`.

## Day 18: speed

`scripts/benchmark_speed.py`, quality 3, 24 images, 10 runs each after one warm-up, nothing else running:

| Device | Encode | networks | range coder | Decode | networks | range coder |
| --- | --- | --- | --- | --- | --- | --- |
| 12th Gen Intel Core i7-12650H (10 threads) | **363 ms** | 360 ms | 2.9 ms | **559 ms** | 554 ms | 5.1 ms |
| NVIDIA GeForce RTX 3050 A Laptop GPU | **61 ms** | 58 ms | 2.6 ms | **64 ms** | 59 ms | 4.3 ms |

The range coder is not the bottleneck. ONNX Runtime (optional in the plan) was skipped.

## Day 17: web demo

- [`demo/server.py`](../demo/server.py) (FastAPI) and a page in plain TypeScript ([`demo/web/`](../demo/web)). The built page is in git, so running it needs no Node.js.
- Split view against JPEG or WebP at the same size, zoom up to 8×, seven-step walkthrough with the real maps of the photo, interactive chart, `.lz` download and upload, dark theme, phone layout.
- [`demo/build_gallery.py`](../demo/build_gallery.py) writes the same page with precomputed results: 45 seconds, 74 MB. Checked under a sub-path, as on GitHub Pages.
- The [`Dockerfile`](../Dockerfile) was built and run.
- On 7 of the 24 photos at quality 1, JPEG cannot get as small as LatentZip even at its lowest setting. The page says so when it happens, and starts at quality 2, where the sizes match.

### What went wrong

- **JPEG and WebP sometimes got the wrong quality.** To answer faster, the server searched both sizes in parallel on the same image. Pillow's `save()` stores its options on the image object, so the two overwrote each other's quality. It showed up as a WebP "lowest setting" of 344 KB where setting 14 gives 170 KB. Each thread now has its own copy, and a test fails if that is undone.
- **The first bit-cost map made flat areas look expensive**, because its colour scale rose too quickly at the low end.

## Day 20: README, wiki and cleanup

- New README with the logo, and a website built from [`wiki/`](../wiki) with MkDocs: how the codec works, the file format, determinism, results, limits, training. The static demo goes next to it under `/demo/`.
- CI tests Python 3.10, 3.11 and 3.13, and checks that the built page matches its source and that the website has no broken links. A second workflow publishes the website; it only runs when started by hand.
- `notebooks/try_hyperprior.ipynb` writes a real file now.
- Removed: the demo stub, the Gradio extra, and `compressai` from the dev extra (nothing imported it).

## Published

- [Release v0.1.0](https://github.com/dhruvkshah75/LatentZip/releases/tag/v0.1.0) with the four weights files. Downloaded by a fresh install and compared: identical to the local ones.
- [Website](https://dhruvkshah75.github.io/LatentZip/) and [online demo](https://dhruvkshah75.github.io/LatentZip/demo/). The first run of the workflow failed because GitHub answered the checkout with error 503; the same job passed when run again.
- The [Wiki tab](https://github.com/dhruvkshah75/LatentZip/wiki) on GitHub, filled from the same files as the website by [`scripts/sync_wiki.py`](../scripts/sync_wiki.py). 21 pages, with a photo followed step by step, the design decisions, the experiments and a table of all 24 photos.
- The comparison image looked as if JPEG always ruins a photo. README, website and demo now say that both sides are 9 KB on purpose, and that JPEG needs about 28 KB to match this one.

## Still open

- Optional: a fifth quality level (λ = 0.0483), ONNX Runtime timings, an integer h_s.
