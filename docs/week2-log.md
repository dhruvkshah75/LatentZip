# Week 2 log

What was built in Week 2 (Days 8–14 of [the 3-week plan](3-week-plan.md)), what was checked, and what is still open. Updated as the week goes.

## Status

| Day | Topic | Status |
| --- | --- | --- |
| 8 | Launch the hyperprior anchor runs; Huffman warm-up | Runs launched (session 1 of 2); first-hour check and Huffman open |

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
