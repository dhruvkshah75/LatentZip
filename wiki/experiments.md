# Experiments

The codec grew in steps, and each step was measured before the next. The weekly logs in the repository have every detail: [week 1](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week1-log.md), [week 2](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week2-log.md), [week 3](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week3-log.md). This is the short version.

## Step 1: can it rebuild a photo at all?

An encoder and a decoder without any limit on size, trained only to copy photos. After 20 minutes on a laptop GPU it reached 27.8 dB on Kodak.

Replacing the usual ReLU by [GDN](networks.md#gdn-an-activation-made-for-compression) gave 18.6 dB instead of 17.0 dB after five passes over the data, at the price of slower passes (6 seconds instead of 3.5).

## Step 2: make bits cost something

A learned probability curve per channel, and a loss that counts bits. After 90,000 steps, 4.2 hours on a free Kaggle T4:

| On Kodak at 0.534 bits per pixel | PSNR |
|---|---|
| **This model** | **31.29 dB** |
| JPEG | 29.39 dB |
| WebP | about 31.6 dB |

Better than JPEG, not yet as good as WebP.

## Step 3: predict every value

The hint. Two models were trained from scratch for 200,000 steps, 8.5 hours each, side by side on two T4s:

| Step | λ = 0.025: bpp | PSNR | λ = 0.0067: bpp | PSNR |
|---|---|---|---|---|
| 1,000 | 0.720 | 21.89 dB | 0.408 | 22.05 dB |
| 10,000 | 0.985 | 28.83 dB | 0.484 | 27.76 dB |
| 30,000 | 0.936 | 31.49 dB | 0.477 | 29.28 dB |
| 100,000 | 0.866 | 32.71 dB | 0.441 | 30.00 dB |
| 200,000 | 0.849 | 33.29 dB | 0.439 | 30.55 dB |

Measured on four validation crops during training, so the numbers differ from the Kodak results. The file size first rises while the network learns to keep more detail, and then falls for the rest of the run.

On Kodak, these two models were the first to beat WebP.

## Step 4: the other two quality levels

Fine-tuned for 140,000 steps from the finished models. Looking back, most of that was unnecessary:

| Step | λ = 0.013: bpp | PSNR |
|---|---|---|
| 250 | 0.690 | 32.21 dB |
| 10,000 | 0.643 | 31.99 dB |
| 60,000 | 0.634 | 32.01 dB |
| 140,000 | 0.632 | 32.19 dB |

After 10,000 steps there was little left to gain.

## Step 5: real files

Until here every size was an estimate. The range coder, the integer tables and the file format turned the estimates into files, which came out [0.32% to 0.53% larger](results.md).

## What did not work

**One learning rate for everything.** With 1e-3 for all weights, the networks blew up within 50 steps. The probability curves need a high rate (1e-2), the networks a low one (1e-4).

**16-bit floats everywhere.** They make training 1.7 times faster on a T4, but tiny probabilities round to 0 and large squares inside GDN overflow. Those two parts stay in 32 bits.

**Rounding probabilities the obvious way.** With plain rounding and a minimum of 1 per slot, wide tables ended up with over a thousand counts too many, because thousands of unlikely values were each raised to 1. Reserving the 1s first and sharing out the rest fixed it, and choosing the nearest count instead of rounding down cut the loss on the widest table from 0.045 to 0.031 bits per value.

**float32 for the prediction.** It passes every test on one computer, and [fails on another](determinism.md).

**Searching JPEG and WebP sizes in parallel.** The demo did this to answer faster and sometimes showed a WebP file of the wrong quality: the image library keeps its settings on the shared image object. Each search now has its own copy, and a test guards it.
