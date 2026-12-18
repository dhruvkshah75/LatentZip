# Questions and answers

## Using it

**Can I use this instead of JPEG?**
For your own experiments and archives, yes, if you keep the weights. For sharing photos, no: nobody can open a `.lz` file without this program and a 28 MB model.

**Does it lose quality?**
Yes, like JPEG. Every quality level throws information away. For an exact copy use PNG or lossless WebP. PSNR at quality 4 averages 34.8 dB, which is good at normal viewing size but not free of differences.

**Which quality should I pick?**
Start with 3. Use 1 or 2 when size matters most, and 4 when you will zoom in.

**Why does the demo make JPEG look so bad?**
Because both files have the same very small size. JPEG at its normal size looks fine. The demo shows how much of a photo each format can keep in the same number of bytes.

**My photo was already a JPEG. Does it help to convert it?**
The file gets smaller, but the JPEG's damage is already in the pixels, and LatentZip adds its own loss on top. Compress from the original if you have it.

**Does it work without a GPU?**
Yes. A small photo takes about half a second each way on a laptop CPU. Files are the same either way.

**How large can a photo be?**
There is no limit in the format up to 4 billion pixels a side. In practice memory is the limit: an 8.7-megapixel photo was tested on a laptop with 15 GB.

**Can I get the weights without the program downloading them?**
Yes, from the [release page](https://github.com/dhruvkshah75/LatentZip/releases). Put them in `~/.cache/latentzip/`.

## How it works

**Does it invent details, like an image generator?**
No. It is trained to be close to the original on average, so when it has too few bits it blurs rather than makes things up.

**Was it trained on the test photos?**
No. It learned from the DIV2K photos. Kodak was only used to measure.

**What is the neural network needed for, if the range coder does the packing?**
The range coder can only be as good as the probabilities it gets. The networks turn a photo into numbers that are easy to predict, and then predict them.

**Why can it not decode a damaged file partly?**
Every value is read relative to the ones before it. After one wrong bit, the reader is in the wrong place for the rest of the file. The checksum catches this before decoding starts.

**Is it the best learned codec?**
No. It is a design from 2018 without its slowest part. Newer ones are better and much larger.

## The project

**Can I train it on my own kind of images?**
Yes. Put them where the DIV2K photos go and follow [Train a model](training.md). Give the result its own file name, because files made with different weights are not compatible.

**Can I use it in my own project?**
The code and the weights are under the MIT License. The training photos, DIV2K, are for academic use, so check whether that matters for your case.

**I found a mistake.**
Please open an [issue](https://github.com/dhruvkshah75/LatentZip/issues). For a photo that goes wrong, add the photo and the output of `latentzip eval`.
