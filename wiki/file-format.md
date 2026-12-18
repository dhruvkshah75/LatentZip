# The .lz file format

Version 1. All numbers are little-endian. [`latentzip/codec.py`](https://github.com/dhruvkshah75/LatentZip/blob/main/latentzip/codec.py) is the reference.

```text
| header, 26 bytes | z stream | y stream |
```

## Header

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | bytes | Signature, the letters `LZ01` |
| 4 | 1 | u8 | Format version, 1 |
| 5 | 1 | u8 | Quality level, 1 to 4: which model to use |
| 6 | 4 | u32 | Height in pixels |
| 10 | 4 | u32 | Width in pixels |
| 14 | 4 | u32 | Length of the z stream in bytes |
| 18 | 4 | u32 | Length of the y stream in bytes |
| 22 | 4 | u32 | CRC-32 of bytes 0 to 21 and both streams |

A reader must refuse a file with another signature, an unknown version, a length that does not match the two streams, or a wrong checksum. A changed byte anywhere in the file is caught.

## Streams

Both streams are range-coded integers in channel, row, column order.

**z stream.** `z_hat`, 128 channels of ⌈H/64⌉ × ⌈W/64⌉. The table of each value is its channel number. The tables are in the weights file.

**y stream.** `k`, 192 channels of 4⌈H/64⌉ × 4⌈W/64⌉. The table of each value is the index of the smallest of the 64 spreads that is at least the predicted σ.

## Reading a file

1. Check the header.
2. Decode `z_hat`. Its shape follows from the height and width.
3. Run `h_s` on `z_hat` **on the CPU in float64** to get the means and the table indexes. [Why this matters](determinism.md).
4. Decode `k` with those indexes.
5. Run `g_s` on `k + means`, cut off the padding and clamp to the range 0 to 1.

## What a file does not keep

Only pixels. There is no EXIF data, no colour profile and no transparency. Images are treated as 8-bit RGB.

## Compatibility

A file needs the weights it was written with. The four released files are fixed for format version 1: a retrained model would need a new version or a new quality number.
