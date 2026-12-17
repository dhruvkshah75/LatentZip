# Week 2 log

What was built in Week 2 (Days 8–14 of [the 3-week plan](3-week-plan.md)), what was checked, and what is still open. Updated as the week goes.

## Status

| Day | Topic | Status |
| --- | --- | --- |
| 8 | Launch the hyperprior anchor runs; Huffman warm-up | Runs launched (session 1 of 2); first-hour check and Huffman open |
| 9 | Range coder with a static table | Done; 1M skewed symbols round-trip, 0.02% over entropy |

## Day 8: launch the anchor runs

Two from-scratch mean-scale hyperprior runs share one Kaggle session, one process per T4. Session 1 of the plan's two 12-hour sessions; session 2 resumes them on Day 10.

### Kaggle run

[`latentzip-hyperprior-anchors`](https://www.kaggle.com/code/dhruvkshah75/latentzip-hyperprior-anchors), version 1, T4 ×2, internet on, dataset `dhruvkshah75/div2k-latentzip-training`. The notebook clones the repo at `eb80d44` and checks that it sees 2 GPUs.

| Run | GPU | λ | Output |
| --- | --- | --- | --- |
| `l0025` | 0 | 0.025 | `/kaggle/working/l0025/` |
| `l0067` | 1 | 0.0067 | `/kaggle/working/l0067/` |

Each run is started with `CUDA_VISIBLE_DEVICES` set to its GPU:

```
python scripts/train.py --model hyperprior --crops /kaggle/input --out /kaggle/working/l0025 \
    --lmbda 0.025 --steps 200000 --max-hours 11.2 --log-every 250 --image-every 10000 --workers 3
```

- **Settings:** LR 1e-4 for g_a / g_s / h_a / h_s, 1e-2 for the z density, batch 16, 256×256 crops, AMP, gradient clipping at 1. Same `train.py` as Day 6; it already takes `--model hyperprior`, so no code changed.
- **Length:** each process saves and stops after 11.2 h, so the notebook finishes inside Kaggle's 12 h limit and its output is kept. `last.pt` is also written every 30 minutes.
- **Steps:** `--steps 200000` only sets where the LR drops (step 180,000, in session 2). It assumes ≈ 5.5 steps/s per T4 (the factorized model did 6.4; the hyper networks only run on the 16×16 latents). On Day 10, set `--steps` from the speed this session measured.
- **Outputs per run:** `log.csv`, `stdout.txt`, `train_batch.png`, `val_NNNNNNN.png`, `last.pt`. The notebook also saves `curves.png` (train and val loss, bpp, PSNR for both runs).
- **GPU quota:** 4.4 h of 30 h used before launch; this session takes ≈ 11.5 h. Quota resets 19 Dec.

### Checks so far

- Laptop CPU smoke test: 20 hyperprior steps at λ = 0.025 run, log and save a checkpoint (the laptop GPU was full with other programs).
- The Kaggle session was still running after 5 minutes, so the clone and the 2-GPU check passed.
- Kaggle's API shows no output until the session ends, so falling bpp and rising val PSNR are not yet confirmed.

### Still open

- Done-when check: both runs log falling bpp and rising val PSNR after the first hour (read `log.csv` when the session ends).
- Huffman warm-up in C++: round-trip a byte stream.
- Day 10: resume both runs (add this notebook's output as input, `--resume .../last.pt`, `--steps` from the measured speed), then run `scripts/evaluate.py` on them.

## Day 9: range coder with a static table

Done while the anchor runs train. Both checks pass: 1 million symbols decode exactly, and the file is **0.02% larger than the entropy** of the table (target: within 1%).

### What it does, in short

The coder keeps one interval, `[low, low + range)`. Each symbol shrinks it to that symbol's slice: a symbol with probability p keeps a fraction p of the width. Likely symbols barely shrink it, rare ones shrink it a lot. Once the leading byte of `low` can no longer change, that byte is written out and the interval is scaled up by 256 (renormalisation). So the output grows by about −log₂ p bits per symbol, which is the entropy. The decoder runs the same steps: it looks at which slice the bytes fall into, which gives the symbol, then shrinks its interval the same way.

There is no neural network in it: it only needs, for each symbol, its slice `(cum_lo, freq)` of a table that adds up to `total`. On Day 10 those tables come from the hyperprior's Gaussians.

### Code

- [`coder/range_coder.h`](../coder/range_coder.h), [`coder/range_coder.cpp`](../coder/range_coder.cpp): `RangeEncoder::encode(cum_lo, freq, total)` and `finish()` (returns the bytes); `RangeDecoder::target(total)` (where the bytes point, to look the symbol up) then `decode(cum_lo, freq)`.
- 32-bit `range`, byte-wise renormalisation when `range < 2²⁴`. `total` ≤ 2¹⁶ and every `freq` ≥ 1, so each slice is at least 256 wide.
- Carries: adding to `low` can overflow into bytes that look finished. `low` is kept in 64 bits, and the last byte plus any 0xFF bytes after it are held back until a carry can no longer reach them (the scheme LZMA uses). The decoder needs no carry handling.
- Cost of integer division: `range / total` rounds down, so a little of the interval is never used. Here that is 0.02%.

### Test

[`coder/test_range_coder.cpp`](../coder/test_range_coder.cpp), also run by `pytest` through [`tests/test_range_coder.py`](../tests/test_range_coder.py) (compiles with `-Wall -Werror`):

```
g++ -O2 -std=c++17 coder/range_coder.cpp coder/test_range_coder.cpp -o build/test_range_coder && build/test_range_coder
```

| Case | Symbols | Bytes | Entropy (bytes) | Size / entropy |
| --- | --- | --- | --- | --- |
| **Skewed, 32 symbols, total 2¹⁶** | **1,000,000** | **369,581** | **369,511** | **1.0002** |
| Extreme, 65535 : 1 (long carry chains) | 1,000,000 | 42 | 33 | 1.26 (5-byte flush dominates) |
| Uniform, 256 symbols | 100,000 | 100,005 | 100,000 | 1.0001 |
| One symbol | 1 | 5 | 0 | (flush only) |

- All cases decode exactly. The whole test takes 0.06 s.
- A copy with the carry dropped fails 3 of the 4 cases, so the test does catch carry bugs.
- 30 Python tests pass (1 new).

### Still open

- Huffman warm-up (Day 8) skipped: the range coder replaces it.
- Day 10: one table per symbol (table index), the 64 Gaussian CDF tables from the scale table, and an escape for out-of-range values.
