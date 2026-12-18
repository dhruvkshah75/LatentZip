# The big picture

Every lossy image codec does the same three things: describe the image in numbers that are easy to store, round them, and store the rounded numbers in as few bits as possible. JPEG does this with rules people wrote in 1992. LatentZip learns the rules from photos.

![The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y.](images/architecture-light.png#only-light)
![The encoder turns the image into latent y, the range coder stores it, and the decoder rebuilds the image. A second, smaller network turns y into a hint z and predicts the mean and spread of every value of y.](images/architecture-dark.png#only-dark)

## The steps

1. **Encode.** A convolutional network, the encoder, turns the photo into the *latent* `y`: 192 channels at 1/16 of the width and height. Every block of 16 × 16 pixels becomes 192 numbers.
2. **Make a hint.** A second, smaller network sums `y` up in `z`: 128 channels at 1/64 of the width and height. `z` is rounded and goes into the file first.
3. **Predict.** From the rounded `z`, a third network predicts a mean and a spread for every single value of `y`.
4. **Store the difference.** The file holds `k = round(y − mean)`. If the prediction is good, `k` is almost always 0, and the codec *knew* it would be, so it costs close to nothing.
5. **Pack.** A range coder turns the integers into bytes, spending few bits on likely values and many on surprising ones.

The decoder reads `z`, makes the same prediction, reads `k`, adds the mean back and runs the last network, which turns the latent into pixels.

## Why predicting saves bits

A value with probability *p* costs −log₂ *p* bits. A coin flip costs 1 bit. Something that happens 99 times out of 100 costs 0.015 bits.

In the sky of a photo, the model predicts "0, and I am sure". Hundreds of latent values then cost less than one bit together. Around an eye it predicts "about 0, but it could be anything from −10 to 10", and each value costs several bits.

![A photo of two parrots, one latent channel, its predicted spread, and the bits spent on each block](images/inside-kodim23.png)

The map at the bottom right is where one file spends its bits: the faces and outlines of the birds. The blurred background is nearly free. Nobody told the model which parts matter. It follows from what is hard to predict.

## How one number sets the quality

All four networks are trained together to make this as small as possible:

```text
loss = bits per pixel + λ × 255² × mean squared error
```

λ is the exchange rate between size and quality. A large λ makes errors expensive, so the model spends bits to avoid them. Each LatentZip quality level is a model trained with its own λ:

| Quality | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| λ | 0.0035 | 0.0067 | 0.013 | 0.025 |

## Compared with JPEG

| | JPEG | LatentZip |
|---|---|---|
| Describes the image with | a fixed transform of 8 × 8 blocks | networks with 7.0 million learned weights |
| Rounding | a table of step sizes | always to whole numbers; the network learned the scale |
| Probabilities | one table for the whole image | one prediction for every value |
| Typical damage at small sizes | visible blocks, colour steps | smooth, softened texture |
| Speed for one Kodak photo | 1 to 2 ms | [about 60 ms on a laptop GPU](speed.md) |

## Read on

- [The networks](networks.md): layers, shapes and the activation made for compression.
- [Predicting the bits](entropy-model.md): the two probability models.
- [The range coder](range-coder.md): from probabilities to bytes.
