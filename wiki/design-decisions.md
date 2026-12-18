# Design decisions

Why the codec is built this way, what the alternatives were, and what the choice costs.

## A hint, but no context model

The design this codec is based on (Minnen et al., 2018) has two ways of predicting the latent: a hint, and a *context model* that also looks at the neighbours already decoded. Together they give smaller files.

LatentZip uses only the hint. With a context model, each position has to wait for the ones before it, so the network runs once per position, 1,536 times for a small photo. With the hint alone it runs once, and everything is decoded in one go.

**Cost:** larger files than the full model would give. **Gain:** decoding in [64 ms](speed.md) instead of seconds, and much simpler code.

## Four models instead of one adjustable one

Each quality level has its own weights, trained with its own λ. A single model with a quality dial is possible, but needs extra inputs and more training.

**Cost:** four files of 28 MB, and nothing between the levels. **Gain:** each level is as good as this architecture can be at that size. Two levels were fine-tuned from the other two, which saved about a third of the training.

## A range coder instead of Huffman codes

A Huffman code spends at least one whole bit per value. Here the average value costs about a third of a bit at quality 1 and one bit at quality 4, and most cost almost nothing. One bit for each of the 294,912 values would already be 37 KB for a small photo, three times the size of an average file at quality 1.

A range coder has no such limit. ANS, the modern alternative, is as small and can be faster, but it decodes in the opposite order from encoding, and the range coder takes only [3 to 5 ms](speed.md) of the total. There was nothing to win.

## 64 tables instead of exact curves

Every latent value has its own predicted spread, so in principle its own probability curve. Building a table for each of 300,000 values would be slow, so the spread is rounded up to one of 64 values between 0.11 and 256, evenly spaced on a logarithmic scale.

**Cost:** part of the 0.3% to 0.5% by which real files exceed the estimate.

## An escape instead of a limit

A table covers all but a billionth of the probability. Clamping the rare values outside would be simpler, but would damage the picture without warning. Storing them after an escape code costs a few dozen bits when it happens, and means that any photo can be compressed.

## Prediction in float64 on the CPU

This is the one place where the last digit of a calculation matters. float32 is the normal choice, and broke [87 of 96 files](determinism.md) when the decoding processor worked slightly differently. float64 broke none.

**Cost:** about 40 ms per photo, even on a GPU. **Not solved:** it is a matter of overwhelming odds, not a proof. Whole-number arithmetic would be one, but needs a network trained for it.

## Tables shipped with the weights

The tables for the hint are computed from learned weights. Each computer could compute them itself, and they would almost always agree. "Almost always" is not good enough for a file format, so they are computed once and stored in the weights file.

## A checksum over everything

If a single byte of the compressed data changes, everything after it decodes to noise, and nothing in the data reveals that. So a file starts with a CRC-32 over its header and both streams, and a damaged file is refused with a message. It costs 4 bytes.

## Training for squared error

The training goal is the mean squared error, which is what PSNR measures. It is simple, stable, and easy to compare with published results.

**Cost:** squared error prefers a smooth average over plausible detail, so grass and fur look soft at low quality. Models trained for MS-SSIM or with an adversarial loss look sharper and score lower on PSNR.

## Padding to a multiple of 64

The hint is at 1/64 of the size, so height and width must divide by 64. Smaller photos are extended by repeating their last row and column, which is cheap to store because it is easy to predict. The header keeps the real size, and the decoder cuts the rest off.

**Cost:** visible only for tiny images. A 65 × 33 image is stored as 128 × 64.

## JPEG and WebP as the comparison

They are the formats people use, and their encoders are on every computer. Newer formats such as AVIF, HEIC and JPEG XL are better than both and are not part of this comparison. The [limits page](limits.md) says so too.
