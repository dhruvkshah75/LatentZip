# Size and quality

Everything here is measured on real `.lz` files for the 24 photos of the [Kodak suite](https://r0k.us/graphics/kodak/), which none of the models saw in training.

## Per quality level

| Quality | λ | Bits per pixel | Estimated by the model | Difference | PSNR | MS-SSIM |
|---|---|---|---|---|---|---|
| 1 | 0.0035 | 0.256 | 0.255 | +0.32% | 30.28 dB | 0.9520 |
| 2 | 0.0067 | 0.379 | 0.377 | +0.39% | 31.68 dB | 0.9672 |
| 3 | 0.013 | 0.546 | 0.544 | +0.38% | 33.45 dB | 0.9782 |
| 4 | 0.025 | 0.760 | 0.756 | +0.53% | 34.79 dB | 0.9852 |

*Bits per pixel* is the whole file, header included. An uncompressed photo has 24. *PSNR* measures how close the pixels are, *MS-SSIM* how close the structures look. Higher is better for both.

The *difference* is what a real file costs on top of the model's ideal: rounding the probabilities to 16 bits, rounding σ up to one of 64 tables, and the 26-byte header.

## Against JPEG and WebP

![PSNR against bits per pixel: LatentZip is above WebP, and WebP is above JPEG](images/rd-psnr.png)

![MS-SSIM against bits per pixel: the same order](images/rd-ms-ssim.png)

The BD-rate sums a pair of curves up in one number: the average change in file size at the same quality.

| File size of LatentZip | At the same PSNR | At the same MS-SSIM |
|---|---|---|
| compared with JPEG | **−53.0%** | **−45.4%** |
| compared with WebP | **−28.3%** | **−32.2%** |

## How it was measured

- JPEG and WebP files are made by Pillow with its default settings at qualities 5 to 95. Slower encoders such as MozJPEG, or WebP with more effort, would do somewhat better.
- Decoded images are rounded to 8 bits before measuring, like a saved PNG.
- Size, PSNR and MS-SSIM are averaged over the 24 photos first. The BD-rate is a cubic fit to those average curves. For MS-SSIM it uses the decibel scale, −10 log₁₀(1 − MS-SSIM).
- The models were trained for mean squared error, which is what PSNR measures. They were not tuned for MS-SSIM.

## Reproduce the numbers

Download the 24 photos, then run one command. It takes under a minute on a laptop GPU, plus a few minutes the first time for the JPEG and WebP curves.

```bash
mkdir -p data/kodak
for i in $(seq -w 1 24); do curl -fo data/kodak/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png; done
```

```bash
python scripts/evaluate.py --all
```

The tables go to `results/kodak_results.md` and the figures to `docs/images/`.
