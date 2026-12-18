# Glossary

**Bits per pixel (bpp)**
:   File size in bits divided by the number of pixels. Raw RGB has 24.

**BD-rate**
:   The average difference in file size between two codecs at the same quality, in percent. Negative means smaller files.

**Entropy**
:   The smallest average number of bits a set of values can be stored in, given their probabilities.

**Escape**
:   The slot in a table that stands for "outside this table". The value follows in plain bits.

**GDN**
:   Generalized divisive normalization, the activation between the layers. Divides each channel by the strength of related ones.

**Hint, `z`, hyperprior**
:   A small summary of the latent, stored first, from which the rest is predicted. Papers call the prediction a *prior*, and the model of the hint a *hyperprior*.

**λ (lambda)**
:   The exchange rate between file size and error during training. One value per quality level.

**Latent, `y`**
:   The grid of numbers the encoder makes from a photo: 192 channels at 1/16 of the width and height.

**MS-SSIM**
:   Multi-scale structural similarity: compares structure at five sizes. 1 means identical.

**PSNR**
:   Peak signal-to-noise ratio in decibels. Measures the mean squared error of the pixels; 3 dB more means half the error.

**Range coder**
:   Turns values and their probabilities into bytes, close to the entropy. A form of arithmetic coding.

**Scale, σ**
:   The predicted spread of a latent value: how unsure the prediction is.
