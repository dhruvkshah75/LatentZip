# Predicting the bits

An entropy model gives every possible value a probability. The better it predicts, the smaller the file. LatentZip has two, because the hint and the latent are in different positions. The code is in [`latentzip/entropy.py`](https://github.com/dhruvkshah75/LatentZip/blob/main/latentzip/entropy.py).

## The latent: one Gaussian per value

Every value of `y` gets its own bell curve, with a mean μ and a spread σ that the network `h_s` predicts from the hint. The file stores `k = round(y − μ)`, and the probability of `k` is the area under the curve one unit wide:

```text
p(k) = Φ( (k + ½) / σ ) − Φ( (k − ½) / σ )
```

Φ is the cumulative normal distribution. A small σ puts nearly all the area on `k = 0`, which then costs almost nothing.

| σ | Cost of an average value |
|---|---|
| 0.11 | 0.0001 bits |
| 1.3 | 2.4 bits |
| 5.6 | 4.5 bits |
| 28 | 6.9 bits |

This design is the *mean-scale hyperprior* of Minnen et al. (2018), without its autoregressive context model. The context model saves more bits, but it has to decode one position after another, which is slow. Without it, all of `y` is predicted at once.

## The hint: one learned curve per channel

`z` goes first, so there is nothing to predict it from. Each of its 128 channels has its own probability curve, shared by all positions. The curve is not a Gaussian: it is a tiny network that can only rise from 0 to 1, so it can take whatever shape the data has (Ballé et al., 2018).

The hint costs about 4% to 6% of a file, and saves far more than that in the latent.

## What the hint buys

The project first trained a model without a hint, where every channel of `y` has one fixed curve. Both models below were trained with λ = 0.013:

| Model | Bits per pixel | PSNR |
|---|---|---|
| One fixed curve per channel | 0.534 | 31.29 dB |
| With the hint | 0.544 | 33.45 dB |

That is 2.2 dB more for almost the same size. The second model also trained for longer, so not all of the difference comes from the hint.

## From curves to integer tables

A range coder cannot work with real-valued curves, because encoder and decoder must agree on every bit. So the curves become tables of whole numbers that add up to 2¹⁶:

- **For the latent**, 64 fixed tables for 64 spreads between 0.11 and 256. Each predicted σ is rounded up to the nearest one.
- **For the hint**, one table per channel, computed once from the trained curves and shipped inside the weights file.

Every possible value gets a count of at least 1, or it could not be stored. A last slot, the *escape*, stands for everything outside the table. [The range coder](range-coder.md) explains how it is used.

Together with the range coder itself, this rounding makes real files 0.32% to 0.53% larger than the model's ideal.
