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

## Photo by photo

Quality 3, with JPEG and WebP files made as large as fits in the same number of bytes:

| Photo | Size | LatentZip | JPEG | WebP | Over JPEG | Over WebP |
|---|---|---|---|---|---|---|
| kodim01 | 44.1 KB | 31.39 dB | 28.00 dB | 30.14 dB | +3.39 | +1.24 |
| kodim02 | 18.5 KB | 33.91 dB | 30.23 dB | 32.79 dB | +3.67 | +1.12 |
| kodim03 | 14.9 KB | 36.11 dB | 30.32 dB | 34.18 dB | +5.79 | +1.93 |
| kodim04 | 19.1 KB | 34.20 dB | 29.97 dB | 32.37 dB | +4.22 | +1.82 |
| kodim05 | 45.3 KB | 31.63 dB | 26.96 dB | 29.41 dB | +4.66 | +2.21 |
| kodim06 | 31.0 KB | 32.52 dB | 28.60 dB | 30.75 dB | +3.92 | +1.76 |
| kodim07 | 20.9 KB | 35.42 dB | 30.02 dB | 33.64 dB | +5.40 | +1.78 |
| kodim08 | 48.1 KB | 30.79 dB | 27.14 dB | 29.63 dB | +3.65 | +1.17 |
| kodim09 | 15.6 KB | 35.65 dB | 29.85 dB | 33.88 dB | +5.80 | +1.77 |
| kodim10 | 17.5 KB | 35.26 dB | 30.12 dB | 33.54 dB | +5.15 | +1.73 |
| kodim11 | 27.4 KB | 32.97 dB | 29.06 dB | 31.58 dB | +3.91 | +1.39 |
| kodim12 | 15.8 KB | 35.27 dB | 30.45 dB | 34.01 dB | +4.82 | +1.27 |
| kodim13 | 55.1 KB | 29.07 dB | 25.88 dB | 27.82 dB | +3.18 | +1.25 |
| kodim14 | 35.3 KB | 32.02 dB | 28.10 dB | 30.04 dB | +3.93 | +1.98 |
| kodim15 | 18.0 KB | 34.24 dB | 29.88 dB | 32.67 dB | +4.36 | +1.57 |
| kodim16 | 19.8 KB | 34.14 dB | 30.04 dB | 32.36 dB | +4.10 | +1.79 |
| kodim17 | 18.9 KB | 34.59 dB | 29.74 dB | 32.88 dB | +4.85 | +1.70 |
| kodim18 | 34.6 KB | 31.46 dB | 27.93 dB | 29.74 dB | +3.54 | +1.72 |
| kodim19 | 23.9 KB | 33.28 dB | 29.34 dB | 31.54 dB | +3.94 | +1.74 |
| kodim20 | 17.0 KB | 34.94 dB | 30.11 dB | 33.57 dB | +4.83 | +1.37 |
| kodim21 | 27.5 KB | 32.98 dB | 29.04 dB | 31.22 dB | +3.94 | +1.76 |
| kodim22 | 27.1 KB | 32.86 dB | 29.56 dB | 31.14 dB | +3.31 | +1.72 |
| kodim23 | 12.6 KB | 36.61 dB | 29.33 dB | 33.85 dB | +7.28 | +2.75 |
| kodim24 | 35.8 KB | 31.39 dB | 27.82 dB | 30.06 dB | +3.57 | +1.33 |

- **File size follows the content.** The quality level fixes how much error is acceptable, not how many bytes are used. The parrots (`kodim23`) take 12.6 KB, a mountain stream full of detail (`kodim13`) 55.1 KB.
- **It wins on every photo.** The smallest lead over WebP at this level is 1.12 dB. Over all four levels it is 0.31 dB, on one photo at quality 4.
- **On average**, the lead at equal size is:

| Quality | Over JPEG | Over WebP |
|---|---|---|
| 1 | 6.92 dB | 1.72 dB |
| 2 | 4.95 dB | 1.55 dB |
| 3 | 4.38 dB | 1.66 dB |
| 4 | 3.75 dB | 1.19 dB |

At quality 1, JPEG cannot get as small as LatentZip on 7 of the 24 photos, even at its lowest setting. There it is compared at its smallest size, with more bytes than LatentZip.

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
