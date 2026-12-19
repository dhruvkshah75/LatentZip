<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
  <img src="docs/images/logo-light.png" alt="LatentZip" width="240">
</picture>

**A neural image codec written from scratch in PyTorch and C++.**<br>
53% fewer bits than JPEG and 28% fewer than WebP for the same PSNR, measured on real files.

[![CI](https://github.com/dhruvkshah75/LatentZip/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruvkshah75/LatentZip/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0a86c8)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0a86c8)](LICENSE)

[Live demo](https://latentzip.vercel.app/) &nbsp;|&nbsp; [Wiki](https://latentzip.vercel.app/wiki/) &nbsp;|&nbsp; [Quick start](#quick-start) &nbsp;|&nbsp; [Results](#results)

</div>

![The demo page: the same photo at the same file size, 9.1 KB as LatentZip on the left and 9.0 KB as JPEG on the right. The JPEG shows large blocks and has lost most of its colour.](docs/images/demo-compare.png)

> **Both sides are the same photo at the same tiny file size, about 9 KB.** This is not how JPEG normally looks: at its usual quality (75) it looks fine, but this photo then takes 42 KB. The image shows what each format can do with only 9 KB. To match the left side, JPEG needs about 28 KB, three times as much.

Instead of hand-designed rules like JPEG's, LatentZip learned how to compress from photos. One network turns an image into a small grid of numbers, a second one predicts those numbers, and a C++ range coder packs what is left into a `.lz` file.

## Quick start

### Download the program (no Python)

One file with everything in it, 140 to 170 MB. It works offline and runs on the CPU. Get the one for your system from the [latest release](https://github.com/dhruvkshah75/LatentZip/releases/latest):

| System | File |
|---|---|
| Linux, x86-64 | `latentzip-linux-x64` |
| Linux, ARM64 | `latentzip-linux-arm64` |
| macOS, Apple Silicon | `latentzip-macos-arm64` |
| Windows, 64-bit | `latentzip-windows-x64.exe` |

On Linux and macOS, run these in the folder you saved it to (use your file's name):

```bash
chmod +x latentzip-linux-x64
./latentzip-linux-x64 photo.png                          # writes photo.lz
./latentzip-linux-x64 photo.lz                           # turns it back into a PNG
./latentzip-linux-x64 compress photo.png -q 4 -o best.lz # quality 1 (smallest) to 4 (best)
```

On Windows you can also drag a photo or a `.lz` file onto the `.exe`. Without `-o`, no file is overwritten.

- **Photos:** PNG, JPEG and BMP.
- **Memory:** large photos need a lot. A 3-megapixel photo takes about 1.4 GB, a 12-megapixel one about 5.5 GB and half a minute on a laptop CPU.
- **Needs:** on Linux, glibc 2.34 or newer (Ubuntu 22.04, Debian 12). On macOS, version 15 or newer. On Windows, the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), which most PCs already have.
- **Warnings:** the programs are not signed. On Windows choose *More info > Run anyway*; on macOS allow it under *System Settings > Privacy & Security*.

It reads and writes the same `.lz` files as the Python package below, which is the one to use for an NVIDIA GPU. To build the program yourself, install the package, CMake and a C++ compiler, then run `pip install onnx && python standalone/build.py`.

### Install the Python package

Needs Python 3.10 or newer and a C++17 compiler such as `g++`. A GPU is optional.

```bash
git clone https://github.com/dhruvkshah75/LatentZip.git
cd LatentZip
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

```bash
latentzip compress photo.png -q 3 -o photo.lz      # quality 1 (smallest) to 4 (best)
latentzip decompress photo.lz -o decoded.png
latentzip eval photo.png -q 3                      # size, PSNR, MS-SSIM and time
```

The weights (28 MB per quality level) are downloaded from the [release](https://github.com/dhruvkshah75/LatentZip/releases) on first use.

In Python:

```python
from latentzip.codec import Codec, compress, decompress, load_image, tensor_to_image

codec = Codec.load(3, device="cuda")                # or "cpu"
data = compress(load_image("photo.png"), codec)     # the bytes of a .lz file
tensor_to_image(decompress(data, {3: codec})).save("decoded.png")
```

## Results

Mean over the 24 Kodak images, from real `.lz` files. Each quality level is a separate model, trained with its own λ.

| Quality | λ | bpp (real file) | bpp (model's estimate) | Gap | PSNR | MS-SSIM |
|---|---|---|---|---|---|---|
| 1 | 0.0035 | 0.256 | 0.255 | +0.32% | 30.28 dB | 0.9520 |
| 2 | 0.0067 | 0.379 | 0.377 | +0.39% | 31.68 dB | 0.9672 |
| 3 | 0.013 | 0.546 | 0.544 | +0.38% | 33.45 dB | 0.9782 |
| 4 | 0.025 | 0.760 | 0.756 | +0.53% | 34.79 dB | 0.9852 |

BD-rate, the average difference in file size at equal quality:

| LatentZip against | at equal PSNR | at equal MS-SSIM |
|---|---|---|
| JPEG | **−53.0%** | **−45.4%** |
| WebP | **−28.3%** | **−32.2%** |

JPEG and WebP are encoded with Pillow's default settings.

| | |
|---|---|
| ![PSNR against bits per pixel: LatentZip is above WebP, and WebP is above JPEG](docs/images/rd-psnr.png) | ![MS-SSIM against bits per pixel: the same order](docs/images/rd-ms-ssim.png) |

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <img src="docs/images/architecture-light.png" alt="The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y for the range coder.">
</picture>

1. The **encoder** turns the image into a latent `y`: 192 channels at 1/16 of the width and height.
2. The **hyperprior** sends a short hint `z` that predicts a mean and a spread for every value of `y`. Values that are easy to predict cost almost no bits.
3. A **range coder** turns the rounded values into bytes, using those predictions as probabilities.
4. The **decoder** rebuilds the image from `y`.

All the networks are trained together on `bpp + λ · 255² · MSE`, so λ sets the balance between file size and quality. The design is the mean-scale hyperprior of [Minnen et al. (2018)](https://arxiv.org/abs/1809.02736) without the autoregressive context model, and has 7.0 M parameters.

![A photo of two parrots, one latent channel, its predicted spread, and the bits spent on each block: the birds' faces cost the most, the blurred background almost nothing](docs/images/inside-kodim23.png)

The [wiki](https://latentzip.vercel.app/wiki/how-it-works/) explains every part, from the [range coder](https://latentzip.vercel.app/wiki/range-coder/) to the [file format](https://latentzip.vercel.app/wiki/file-format/).

## Engineering notes

**Real against estimated size.** Papers often report the size a model predicts, without writing a file. Here both are measured, and real files are 0.32% to 0.53% larger. The difference comes from rounding probabilities to 16-bit integer tables, rounding each predicted spread up to one of 64 tables, and a 26-byte header.

**Determinism.** The decoder repeats the encoder's prediction. If one predicted spread differs in its last digit and lands in another table, the rest of the file decodes to noise. So the prediction network always runs on the CPU in float64. float32 was not enough: with different CPU kernels, only 9 of 96 files survived. With float64, all 96 (24 images × 4 qualities) decode bit for bit identically on the same CPU, from GPU to CPU, and with the different kernels. All 96 files written on a second machine, a server with an AMD processor, also decode correctly on the Intel laptop. [More](https://latentzip.vercel.app/wiki/determinism/)

**Speed.** One 768×512 image at quality 3, mean of 10 runs over the 24 images:

| Device | Encode | networks | range coder | Decode | networks | range coder |
|---|---|---|---|---|---|---|
| Intel Core i7-12650H (10 threads) | **363 ms** | 360 ms | 2.9 ms | **559 ms** | 554 ms | 5.1 ms |
| NVIDIA RTX 3050 A Laptop GPU | **61 ms** | 58 ms | 2.6 ms | **64 ms** | 59 ms | 4.3 ms |

**Limits.** It is made for photos: on screenshots and diagrams, WebP or PNG do better. A file opens only with the weights that wrote it. [All limits](https://latentzip.vercel.app/wiki/limits/)

## Web demo

**Online at [latentzip.vercel.app](https://latentzip.vercel.app/).** Compare LatentZip with JPEG and WebP at the same file size, zoom in to single pixels, and follow a photo through the codec step by step, in 3-D.

To run it with your own photos:

```bash
pip install -e ".[demo]"
python demo/server.py            # then open http://localhost:7860
```

Or in Docker, on the CPU:

```bash
docker build -t latentzip . && docker run --rm -p 7860:7860 latentzip
```

`python demo/build_gallery.py` writes a version that needs no server. The [demo page of the wiki](https://latentzip.vercel.app/wiki/web-demo/) covers hosting it on Hugging Face Spaces.

## Reproduce the numbers

Download the 24 [Kodak images](https://r0k.us/graphics/kodak/):

```bash
mkdir -p data/kodak
for i in $(seq -w 1 24); do curl -fo data/kodak/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png; done
```

```bash
python scripts/evaluate.py --all           # every table and figure above, from real files
python scripts/check_determinism.py        # needs a CUDA GPU for the cross-device check
python scripts/benchmark_speed.py          # takes a few minutes
```

## Training

Download the [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) training images, cut them into 256×256 crops, then train:

```bash
python scripts/make_crops.py data/DIV2K_train_HR data/crops
python scripts/train.py --model hyperprior --crops data/crops --lmbda 0.025 --steps 200000 --out runs/q4
```

This takes about 8.5 hours on one NVIDIA T4. The [training page](https://latentzip.vercel.app/wiki/training/) covers resuming, fine-tuning another quality level and exporting the weights.

## Project layout

| Path | Contents |
|---|---|
| `latentzip/` | Models, entropy models, the `.lz` codec and the command-line tool |
| `coder/` | C++ range coder, its Python bindings and its test |
| `scripts/` | Data preparation, training, evaluation, benchmarks and weight export |
| `demo/` | Web demo: server, static gallery and page source |
| `standalone/` | The one-file program: C++ source and build script |
| `wiki/` | Source of the website |
| `notebooks/` | Try the codec on your own image |
| `tests/` | Test suite, run with `pip install -e ".[dev]"` and `pytest` |
| `docs/` | Design notes and development logs: [week 1](docs/week1-log.md), [week 2](docs/week2-log.md), [week 3](docs/week3-log.md) |


## References

- Ballé et al., [Variational image compression with a scale hyperprior](https://arxiv.org/abs/1802.01436), ICLR 2018
- Minnen et al., [Joint autoregressive and hierarchical priors for learned image compression](https://arxiv.org/abs/1809.02736), NeurIPS 2018
- [CompressAI](https://github.com/InterDigitalInc/CompressAI), used as a reference for the λ values and loss scaling

## License

[MIT](LICENSE)
