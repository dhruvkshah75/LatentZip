# Command line

`latentzip` has three commands. `latentzip COMMAND --help` lists the options of each.

## Compress

```bash
latentzip compress photo.png                    # writes photo.lz at quality 3
latentzip compress photo.jpg -q 1 -o small.lz   # the smallest file
```

`-q` goes from 1 (smallest file) to 4 (best quality). The input can be any format Pillow reads: PNG, JPEG, WebP, TIFF and more. Grey images and images with transparency are converted to RGB. If a phone photo says it should be shown rotated, the rotation is applied, because a `.lz` file does not keep EXIF data.

## Decompress

```bash
latentzip decompress photo.lz                   # writes photo.png
latentzip decompress photo.lz -o photo.webp
```

The file itself says which quality level it needs. PNG keeps the decoded pixels exactly; a lossy output format would add its own losses.

## Evaluate

```bash
latentzip eval photo.png -q 3
```

Compresses and decodes in memory and prints what happened. For the Kodak photo of two parrots:

```text
image           768 x 512, quality 3, on cuda
size            12,552 bytes, 0.255 bpp (94x below raw)
estimated size  12,480 bytes (real is +0.58%)
PSNR            36.61 dB
MS-SSIM         0.9824
time            encode 57 ms, decode 81 ms
```

## Choosing a device

`--device auto` (the default) uses a CUDA GPU if there is one. `--device cpu` and `--device cuda` force the choice. A file written on one can be read on the other: see [Same bits on every machine](determinism.md).
