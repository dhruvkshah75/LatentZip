---
title: A neural image codec written from scratch
hide: [navigation, toc]
---

<div class="intro" markdown>
<p class="mark"><img class="on-light" src="images/mark-light.svg" alt="LatentZip"><img class="on-dark" src="images/mark-dark.svg" alt="LatentZip"></p>

# The same photo quality in less than half the bits of JPEG

LatentZip is an image codec that learned to compress. A neural network turns a photo into a small grid of numbers, a second one predicts those numbers, and a range coder written in C++ packs what is left into a real `.lz` file. On the 24 Kodak photos it needs **53% fewer bits than JPEG** and **28% fewer than WebP** for the same PSNR.

<a class="md-button md-button--primary" href="https://latentzip.vercel.app/">Try the demo</a>
[Install it](install.md){ .md-button }
</div>

[![The demo page: the same photo of two parrots, 9.1 KB as LatentZip on the left and 9.0 KB as JPEG on the right. The JPEG shows large blocks and has lost most of its colour.](images/demo-compare.png)](web-demo.md)

**Both sides are the same photo at the same tiny file size, about 9 KB.** This is not how JPEG normally looks: at its usual quality (75) it looks fine, but this photo then takes 42 KB. The image shows what each format can do with only 9 KB. To match the left side, JPEG needs about 28 KB, three times as much.

| This photo as | Size | PSNR |
|---|---|---|
| PNG, no loss | 558 KB | exact |
| JPEG, quality 75 | 41.9 KB | 37.1 dB |
| JPEG, quality 50 | 27.8 KB | 35.1 dB |
| WebP, quality 50 | 16.8 KB | 35.2 dB |
| **LatentZip, quality 2** | **9.1 KB** | **35.0 dB** |
| JPEG, quality 5 | 9.0 KB | 25.2 dB |

## What it is

JPEG was designed by people: a fixed transform, fixed tables, fixed rules for 8 × 8 blocks. LatentZip has no such rules. It was shown 800 photos, cut into 40,000 crops, and adjusted 7 million numbers until photos came back as close as possible from as few bits as possible.

The result is a complete codec, not only a trained network:

- **It writes real files.** Many projects stop at the size a model *predicts*. Here the bits are written, read back and counted. Real files are 0.32% to 0.53% larger than predicted.
- **Files open on other machines.** Files written on a GPU, and on a server with a different processor, decode to the same picture on a laptop CPU. That is [harder than it sounds](determinism.md).
- **It is built from scratch.** The networks, both probability models, the training loop, the integer tables, the range coder and the file format are all in the repository, in short files with comments that say why.
- **It is measured honestly.** Every number on these pages comes from a script you can run, and there is a page on [what it does badly](limits.md).

## How it works, in one picture

![The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y.](images/architecture-light.png#only-light)
![The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y.](images/architecture-dark.png#only-dark)

1. The **encoder** turns every block of 16 × 16 pixels into 192 numbers, the *latent*.
2. A smaller network sums the latent up in a **hint**, which goes into the file first and takes 4% to 6% of it.
3. From the hint, both sides **predict** every latent value: a best guess, and how far off it may be.
4. Only the **difference** from the guess is stored. At quality 2, 88% of those differences are exactly 0.
5. The **range coder** gives likely values few bits and surprising ones many.
6. The **decoder** adds the guess back and turns the latent into pixels.

[The big picture](how-it-works.md) explains this in five minutes. [One photo, step by step](walkthrough.md) follows the parrots through every stage with the real numbers.

## Results

Averages over the 24 Kodak photos, from real files:

| Quality | Bits per pixel | Average file | Smaller than PNG | PSNR | MS-SSIM |
|---|---|---|---|---|---|
| 1 | 0.256 | 12.6 KB | 59 times | 30.28 dB | 0.952 |
| 2 | 0.379 | 18.6 KB | 39 times | 31.68 dB | 0.967 |
| 3 | 0.546 | 26.8 KB | 27 times | 33.45 dB | 0.978 |
| 4 | 0.760 | 37.4 KB | 19 times | 34.79 dB | 0.985 |

| File size of LatentZip | At equal PSNR | At equal MS-SSIM |
|---|---|---|
| compared with JPEG | **−53.0%** | **−45.4%** |
| compared with WebP | **−28.3%** | **−32.2%** |

At the same file size, LatentZip has a higher PSNR than WebP on **every one of the 24 photos at every quality level**. The [results page](results.md) has the curves and the list, photo by photo.

| One 768 × 512 photo | Encode | Decode |
|---|---|---|
| Laptop GPU (RTX 3050 A) | 61 ms | 64 ms |
| Laptop CPU (Core i7-12650H) | 363 ms | 559 ms |

## Start in two minutes

```bash
git clone https://github.com/dhruvkshah75/LatentZip.git
cd LatentZip
python -m venv .venv && source .venv/bin/activate
pip install -e .

latentzip compress photo.png -q 3 -o photo.lz
latentzip decompress photo.lz -o decoded.png
```

The [install page](install.md) covers machines without a GPU, offline use and what to do when something fails.

## All pages

**Use it**

| Page | What it answers |
|---|---|
| [Install](install.md) | What do I need, and where do the weights come from? |
| [Command line](cli.md) | How do I compress, open and measure a file? |
| [Python](python.md) | How do I use it in my own code, or look inside a file? |
| [Web demo](web-demo.md) | How do I run or host the comparison page? |
| [Questions and answers](faq.md) | Can I use this instead of JPEG? Why does it need weights? |

**How it works**

| Page | What it answers |
|---|---|
| [The big picture](how-it-works.md) | What is the idea, without the mathematics? |
| [One photo, step by step](walkthrough.md) | What happens to a real photo, number by number? |
| [The networks](networks.md) | Which layers, which shapes, and what is GDN? |
| [Predicting the bits](entropy-model.md) | Where do the probabilities come from? |
| [The range coder](range-coder.md) | How do probabilities become bytes? |
| [The .lz file format](file-format.md) | What is every byte in a file? |
| [Same bits on every machine](determinism.md) | Why can a decoder fail on another computer, and how is that avoided? |
| [Design decisions](design-decisions.md) | Why this way and not another? |

**Results and development**

| Page | What it answers |
|---|---|
| [Size and quality](results.md) | How good is it, on every photo? |
| [Speed](speed.md) | How long does it take, and where does the time go? |
| [Limits](limits.md) | When should I use something else? |
| [Experiments](experiments.md) | What was tried on the way, and what failed? |
| [Train a model](training.md) | How do I make my own? |
| [Project guide](development.md) | How is the code organised, tested and released? |
| [Glossary](glossary.md) | What does that word mean? |

## Status

Version 0.1.0, December 2026. The file format is frozen at version 1, and the weights are [released](https://github.com/dhruvkshah75/LatentZip/releases). Possible next steps are a fifth, higher quality level and a prediction network in whole-number arithmetic. The code is under the MIT License.
