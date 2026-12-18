# Same bits on every machine

The decoder repeats the encoder's prediction to know which table each value was coded with. If it picks a different table for a single value, it misreads that value, loses its place, and everything after it turns to noise.

Neural networks make this a real danger. A GPU and a CPU, or two different CPUs, add the same numbers in a different order and get results that differ in the last digit. That is harmless for an image. But if a predicted spread sits right at the border between two tables, the last digit decides.

## How LatentZip handles it

- **The prediction always runs on the CPU in float64**, on both sides, even if the other networks use a GPU. Its input, the hint, is made of whole numbers, so both sides start from exactly the same values.
- **The tables are never recomputed from learned weights.** The ones for the hint ship with the weights. The 64 tables for the latent come from fixed constants in float64.
- **Only the prediction needs this care.** The encoder's networks may differ by machine, because their result is rounded and stored. The decoder's last network may differ too: it only changes a pixel by a tiny amount.

## Why float64, when float32 is usual

With float32, the spreads of 294,912 values per photo land close enough to a table border that a different CPU code path flips a few of them. We measured it by encoding with Intel's oneDNN kernels and decoding with PyTorch's plain ones, as a stand-in for another kind of CPU:

| Prediction runs in | Files that decode identically |
|---|---|
| float32 | 9 of 96 |
| **float64** | **96 of 96** |

In float64 the differences are hundreds of millions of times smaller, so hitting a border by chance is no longer realistic. It costs about 40 ms per photo.

## What was verified

All 24 Kodak photos at all 4 qualities, 96 files. The decoded integers and table indexes are compared bit for bit with the encoder's.

| Check | Identical |
|---|---|
| Encode and decode on the same CPU | 96 of 96 |
| Encode on an NVIDIA RTX 3050 laptop GPU, decode on the CPU | 96 of 96 |
| The same GPU files, decoded with different CPU kernels on one thread | 96 of 96 |

Then a second machine: the 96 files of the [online demo](https://dhruvkshah75.github.io/LatentZip/demo/) were written on a GitHub server with an AMD EPYC processor. On the Intel laptop, all 96 decode to the same picture, with no pixel value off by more than 1, and compressing the same photos there gives byte-identical files.

Run it yourself with `python scripts/check_determinism.py`.

!!! note "What this does not prove"
    Two machines are not all machines. Float64 makes a mismatch extremely unlikely, but not impossible. A guarantee would need the prediction network to run in whole-number arithmetic (Ballé et al., *Integer networks*, 2019). The file's checksum would not notice a mismatch, because the file itself is intact.
