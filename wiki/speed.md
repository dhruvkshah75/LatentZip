# Speed

Time for one 768 × 512 photo at quality 3, from pixels in memory to bytes in memory and back:

| Device | Encode | networks | range coder | Decode | networks | range coder |
|---|---|---|---|---|---|---|
| Intel Core i7-12650H (10 threads) | **363 ms** | 360 ms | 2.9 ms | **559 ms** | 554 ms | 5.1 ms |
| NVIDIA RTX 3050 A Laptop GPU | **61 ms** | 58 ms | 2.6 ms | **64 ms** | 59 ms | 4.3 ms |

Mean over the 24 Kodak photos, 10 runs each after one warm-up, PyTorch 2.14.

- **The networks take nearly all the time.** The range coder handles about 300,000 values in 3 to 5 ms.
- **The GPU row includes CPU work.** The prediction network always runs on the CPU in float64, so that [files decode the same everywhere](determinism.md).
- **Decoding is slower than encoding on the CPU.** The decoder's transposed convolutions cost more than the encoder's convolutions.
- **Loading** a model takes a second or two and happens once per program.

Pillow's JPEG takes 1 to 2 ms each way for the same photo. A learned codec trades time for size.

Measure your own machine:

```bash
python scripts/benchmark_speed.py                       # a few minutes
python scripts/benchmark_speed.py --images 4 --runs 3   # a quick look
```

## Memory

The networks keep 128 channels at half the photo's width and height, so memory grows with the number of pixels. Photos of about 3 megapixels fit on a GPU with 4 GB. Above that, the parts that do not fit run on the CPU: an 8.7-megapixel photo takes about 7 seconds to encode and 11 to decode this way.
