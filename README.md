# LatentZip

[![CI](https://github.com/dhruvkshah75/LatentZip/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruvkshah75/LatentZip/actions/workflows/ci.yml)

LatentZip is a neural image codec built from scratch in PyTorch and C++. Instead of hand-designed rules like JPEG's, it learns how to compress photos from data. On the Kodak benchmark it needs **47–60% fewer bits than JPEG** and **20–35% fewer than WebP** for the same PSNR.

> **Status:** the models are trained and the C++ range coder is tested on its own. The two are not connected yet, so there is no compressed file format, and the sizes below are estimated from the model's probabilities. See the [roadmap](#roadmap).

## Results

![PSNR against bits per pixel on Kodak: LatentZip is above WebP and JPEG at all four quality levels](docs/images/rd-kodak.png)

Mean over the 24 Kodak images. Each quality level is a separate model, trained with its own λ.

| Quality | λ | bpp | PSNR | MS-SSIM | Bits saved vs JPEG | Bits saved vs WebP |
|---|---|---|---|---|---|---|
| 1 | 0.0035 | 0.255 | 30.28 dB | 0.952 | 60% | 35% |
| 2 | 0.0067 | 0.377 | 31.67 dB | 0.967 | 54% | 30% |
| 3 | 0.013 | 0.544 | 33.45 dB | 0.978 | 52% | 27% |
| 4 | 0.025 | 0.756 | 34.79 dB | 0.985 | 47% | 20% |

Bits saved compares bpp at equal PSNR, read off the average JPEG and WebP curves. Both were encoded with Pillow's default settings.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <img src="docs/images/architecture-light.png" alt="The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y for the range coder.">
</picture>

The pictures are real outputs of the quality 3 model, each showing one channel.

1. The **encoder** turns the image into a latent `y`: 192 channels at 1/16 of the width and height.
2. The **hyperprior** sends a short hint `z` that predicts a mean and a spread for every value of `y`. Values that are easy to predict cost almost no bits.
3. A **range coder** turns the rounded values into bytes, using those predictions as probabilities.
4. The **decoder** rebuilds the image from `y`.

All the networks are trained together on `bpp + λ · 255² · MSE`, so λ sets the balance between file size and quality. The design is the mean-scale hyperprior of [Minnen et al. (2018)](https://arxiv.org/abs/1809.02736) without the autoregressive context model, and has 7.0 M parameters.

## Getting started

Needs Python 3.10 or newer. A GPU is optional.

```bash
git clone https://github.com/dhruvkshah75/LatentZip.git
cd LatentZip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The range coder test also needs `g++`, and is skipped without it.

### Compress an image

Pretrained weights are not published yet. Until they are, [train a model](#training) and save its checkpoint as `checkpoints/hyperprior_q3_lambda0.013.pt`.

The quickest way to see a result is [`notebooks/try_hyperprior.ipynb`](notebooks/try_hyperprior.ipynb), which shows the original and decoded images side by side with their size and quality. In Python:

```python
import torch
from latentzip.codec import load_image, tensor_to_image
from latentzip.models import MeanScaleHyperprior

model = MeanScaleHyperprior().eval()
checkpoint = torch.load("checkpoints/hyperprior_q3_lambda0.013.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"])

x = load_image("photo.png")
with torch.no_grad():
    out = model(x)

bits = sum(-torch.log2(p).sum() for p in out["likelihoods"].values())
print(f"{bits / (x.shape[2] * x.shape[3]):.3f} bits per pixel (estimated)")
tensor_to_image(out["x_hat"]).save("decoded.png")
```

## Training

Download the [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/) training images, cut them into 256×256 crops, then train:

```bash
python scripts/make_crops.py data/DIV2K_train_HR data/crops
python scripts/train.py --model hyperprior --crops data/crops --lmbda 0.025 --steps 200000 --out runs/q4
```

This takes about 8.5 hours on one NVIDIA T4. `--resume runs/q4/last.pt` continues an interrupted run. To train another quality level faster, start from a finished model:

```bash
python scripts/train.py --model hyperprior --crops data/crops --lmbda 0.013 --steps 140000 --init runs/q4/last.pt --out runs/q3
```

Qualities 4 and 2 were trained from scratch. Qualities 3 and 1 were fine-tuned from them.

## Evaluation

Put the 24 [Kodak images](https://r0k.us/graphics/kodak/) in `data/kodak/`, then:

```bash
python scripts/baselines.py                   # JPEG and WebP curves
python scripts/evaluate.py runs/q3/last.pt    # bpp, PSNR and MS-SSIM, compared with JPEG
```

## Project layout

| Path | Contents |
|---|---|
| `latentzip/` | Models, entropy models, loss and metrics |
| `coder/` | C++ range coder and its test |
| `scripts/` | Data preparation, training and evaluation |
| `notebooks/` | Try a trained model on your own image |
| `tests/` | Test suite |
| `docs/` | Design notes and development logs |

For a longer explanation, read [how the network works](docs/how-the-network-works.md). The development logs ([week 1](docs/week1-log.md), [week 2](docs/week2-log.md)) record every experiment.

## Roadmap

- [x] Mean-scale hyperprior trained at four quality levels
- [x] C++ range coder with per-value probability tables
- [ ] Python bindings for the range coder
- [ ] `.lz` file format, with real file sizes in the results
- [ ] Command-line tool and pretrained weights
- [ ] Check that files decode identically on CPU and GPU
- [ ] Demo app and speed benchmarks

## References

- Ballé et al., [Variational image compression with a scale hyperprior](https://arxiv.org/abs/1802.01436), ICLR 2018
- Minnen et al., [Joint autoregressive and hierarchical priors for learned image compression](https://arxiv.org/abs/1809.02736), NeurIPS 2018
- [CompressAI](https://github.com/InterDigitalInc/CompressAI), used as a reference for the λ values and loss scaling

## License

[MIT](LICENSE)
