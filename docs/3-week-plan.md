# LatentZip in 3 weeks

The whole project fits in 21 days at 6–8 hours a day: about 2 hours of study and 4–6 hours of building daily, with about 55 hours of Kaggle sessions (2 T4 GPUs each) training in the background. Each day ends on one checkpoint with a concrete “done when” test, and six milestone gates (M1–M6) tell you whether you are on track. The study roadmap tab stays the deeper reference: each day names the roadmap checkpoint (CP0–CP9) to read.

## At a glance

*[Diagram: 3-week plan · study, build and GPU lanes, gates M1–M6 — see the LatentZip study roadmap doc]*

Week 2 is the critical week: the anchor runs need two full 12-hour Kaggle sessions, so launch them on Day 8 and write the C++ coder while they train.

## Scope for 3 weeks

Three weeks is enough for every deliverable if a few choices are fixed up front. Items marked stretch are only done if the gate before them passed on time.

| Decision | Choice for LatentZip | Why |
| --- | --- | --- |
| Final model | Mean-scale hyperprior, N = 128, M = 192 (CompressAI's `mbt2018-mean` design, written yourself) | Best compression without the slow autoregressive context model |
| Quality levels | 4 levels, λ = 0.0035, 0.0067, 0.013, 0.025; stretch: 0.0483 | Same λ values as CompressAI qualities 2–5, so your numbers are directly comparable |
| Factorized prior | One short smoke run (about 4 GPU hours) | Proves the loss and entropy bottleneck work before the expensive runs |
| Training strategy | Train 2 anchor λ from scratch on 2 T4s at once, fine-tune the rest from them | Roughly halves GPU cost of extra quality levels |
| Training data | Pre-cut 256×256 crops from DIV2K train (800 images) | High-quality photos with no JPEG artifacts |
| Entropy coder | Your own C++ range coder, 16-bit integer CDFs, exposed with pybind11 | The part that turns an estimate into a real file |
| Determinism | Level 1: scale table + integer CDFs + cross-device test; stretch: integer hyper-decoder | Claim cross-platform decoding only if the test passes |
| Demo | Local Gradio app with a JPEG comparison slider | Least code for an interactive side-by-side |
| Speed | Timed PyTorch encode/decode on stated devices; stretch: ONNX Runtime and int8 | Honest numbers first, optimisation second |
| Library use | CompressAI only for pretrained baselines and as reference code | The model, training, coder and evaluation are your own |

## Week 1 (Days 1–7): foundations, evaluation, first models

By Day 7 you have a trusted Kodak evaluation pipeline, a trained factorized-prior model, and the full mean-scale hyperprior code ready for long Kaggle runs. Study goes fastest here: CP0–CP4 and CP6–CP8 are covered in focused 2-hour blocks, using the roadmap tab as the textbook.

### Day 1 — Set up everything

- **Study (CP0):** PyTorch “Learn the Basics”: tensors, autograd, `nn.Module`, the five-step training loop, Dataset/DataLoader.
- **Build:** create the repo (`latentzip/`, `tests/`, `scripts/`, `notebooks/`); install PyTorch with CUDA on the laptop; create a Kaggle account and verify your phone; download the 24 Kodak PNGs and DIV2K train HR (800 images).
- **Done when:** `torch.cuda.is_available()` is `True` on the laptop, a Kaggle GPU notebook prints `nvidia-smi` with 2× T4, and an image → tensor (1, 3, H, W) → PNG round trip is pixel-exact.

### Day 2 — Evaluation harness and classical baselines

- **Study (CP4):** JPEG pipeline, bpp, PSNR, MS-SSIM, rate-distortion curves, BD-rate.
- **Build:** `latentzip/metrics.py` with `bpp`, `psnr`, `ms_ssim` (pytorch-msssim) and `bd_rate` (bjontegaard package, cubic). `scripts/baselines.py` encodes Kodak with Pillow JPEG at quality 5–95 and WebP at quality 5–95, averages bpp and PSNR per setting, and saves CSV + plots.
- **Done when:** JPEG and WebP curves are plotted on one chart, and BD-rate of WebP vs JPEG comes out negative (WebP better).

### Day 3 — Validate the harness with a known model

- **Study (CP1 + CP2):** convolutions, stride, transposed convolutions, autoencoders, the VAE loss and the reparameterisation trick.
- **Build:** run CompressAI's pretrained `bmshj2018-hyperprior` (qualities 1–8) through your harness using its `compress`/`decompress`, measuring real bitstream sizes.
- **Done when:** your PSNR/bpp points sit on CompressAI's published Kodak curve (within about 0.1 dB). From now on, a bad result means a bad model, not a bad measurement.

### Day 4 — Training data and a plain autoencoder

- **Study (CP3):** information content, entropy, cross-entropy, KL, and the CDF formula for the probability of an integer. Do the CP3 exercise in a notebook.
- **Build:** `scripts/make_crops.py` cuts about 40k random 256×256 crops from DIV2K train (optionally after 2× downsampling), saves PNGs, and uploads them as a private Kaggle dataset. Train a plain 4-layer conv autoencoder on the laptop for 20 minutes.
- **Done when:** the Kaggle dataset attaches under `/kaggle/input`, and the autoencoder's reconstructions visibly sharpen between epochs 1 and 5.

### Day 5 — Factorized-prior model and the rate-distortion loss

- **Study (CP6 + Ballé 2017):** rate-distortion loss, uniform-noise relaxation, factorized density model, GDN. Read the paper's method section and figures.
- **Build:** `latentzip/layers.py` (GDN/IGDN with reparameterised positive β, γ), `latentzip/entropy.py` (your own factorized density with learned CDF, likelihood = CDF(y + ½) − CDF(y − ½)), `latentzip/models.py` (`FactorizedPrior`: g_a, g_s, bottleneck), `latentzip/loss.py` (`RateDistortionLoss`).
- **Done when:** on a single batch the loss falls steadily and bpp drops below 1 within a few hundred steps on the laptop, and a unit test checks likelihoods sum to about 1 over integers.

### Day 6 — Kaggle training workflow

- **Study (CP8):** train/val/test discipline, AMP with float32 likelihoods, LR schedule, checkpointing, logging.
- **Build:** `scripts/train.py` with config file, AMP, separate optimiser for entropy-model quantiles (aux loss), checkpoint every 30 minutes, resume from `--resume`, CSV log of loss/bpp/PSNR on 4 validation crops. Benchmark 200 steps on a T4. Launch the factorized run (λ = 0.013, about 4 hours) as a background “Save & Run All” version.
- **Done when:** you know steps/s on a T4 (write it in the budget section), and a run killed and resumed continues its loss curve without a jump.

### Day 7 — Mean-scale hyperprior code

- **Study (CP7 + Ballé 2018 + Minnen 2018 mean-scale part):** side information, Gaussian conditional, scale table.
- **Build:** `MeanScaleHyperprior` in `models.py` (h_a, h_s outputting μ and σ), `GaussianConditional` in `entropy.py` with lower bound on σ and the 64-entry scale table, straight-through rounding for the decoder input. Count parameters and record them in the How it works tab. Evaluate the factorized model on Kodak (estimated bits).
- **Done when:** the hyperprior overfits one batch, its unit tests pass, and **gate M1** passes.

## Week 2 (Days 8–14): train on Kaggle, build the range coder

Week 2 runs two tracks at once: the GPUs train the hyperprior in the background while you write the C++ coder on the laptop, which needs no GPU. By Day 14 you have real `.lz` files and real rate-distortion curves against JPEG and WebP.

### Day 8 — Launch the anchor runs

- **Study (CP5, part 1):** Huffman's 1-bit floor, arithmetic coding as interval narrowing; MacKay chapter 6.
- **Build:** launch two from-scratch mean-scale runs in one Kaggle session, λ = 0.025 on GPU 0 and λ = 0.0067 on GPU 1 (one process per GPU, `CUDA_VISIBLE_DEVICES`). LR 1e-4, batch 16, 256×256 crops. Write the Huffman warm-up in C++.
- **Done when:** both runs log falling bpp and rising validation PSNR after the first hour, and Huffman round-trips a byte stream.

### Day 9 — Range coder with a static table

- **Study (CP5, part 2):** integer range coding, renormalisation, frequency tables with total 2¹⁶, minimum count 1. Witten, Neal and Cleary (1987).
- **Build:** `coder/range_coder.{h,cpp}`: `RangeEncoder::encode(cum_lo, freq, total)` and `RangeDecoder::decode` with 32-bit low/range and byte-wise renormalisation. A C++ test binary encodes 1 million symbols from a skewed distribution.
- **Done when:** decode equals input exactly, and output size is within 1% of the entropy computed from the same table.

### Day 10 — Per-symbol tables and integer CDFs

- **Study:** CompressAI `entropy_models.py`: `_pmf_to_cdf`, `build_indexes`, the tail and overflow (escape) handling.
- **Build:** extend the coder so each symbol carries a table index. In Python, build the 64 quantised Gaussian CDF tables from the scale table (16-bit precision, every symbol ≥ 1 count, one escape slot that codes out-of-range values with a bypass code). Resume the anchor runs for their second session.
- **Done when:** random symbols with random table indices round-trip, including deliberately out-of-range values.

### Day 11 — Python bindings and tests

- **Study:** pybind11 basics (NumPy arrays in, `bytes` out) and scikit-build-core.
- **Build:** `coder/bindings.cpp` exposing `encode(symbols, indexes, cdfs, cdf_lengths, offsets) -> bytes` and the matching `decode`. Build with `pip install -e .`. `tests/test_coder.py` with pytest: 1,000 random round-trips and an entropy-gap check.
- **Done when:** `import latentzip_coder` works and all tests pass.

### Day 12 — Real files

- **Study:** re-read CP9 on the file format.
- **Build:** `latentzip/codec.py` with `compress(img) -> bytes` and `decompress(bytes) -> img`. Pad the image to a multiple of 64. Header: magic `LZ01`, version, quality index, original H and W, then the lengths of the z and y bitstreams. Code z with the factorized CDFs, then y with μ and scale-table indices from h_s(ẑ). Use the latest anchor checkpoint.
- **Done when:** a Kodak image becomes a `.lz` file and back, and the real file size is within 2% of the model's estimated bits.

### Day 13 — Fine-tune the other quality levels

- **Build:** when the anchors finish, start λ = 0.013 from the 0.025 weights and λ = 0.0035 from the 0.0067 weights (about 6 GPU hours each, in parallel). On the laptop, verify that decoded latents equal encoded latents bit for bit on all 24 Kodak images, on the same machine.
- **Done when:** fine-tunes are running, and the same-machine bit-exact test passes for both anchors.

### Day 14 — Real rate-distortion curves (buffer day)

- **Build:** `scripts/evaluate.py` runs every checkpoint over Kodak using real `.lz` sizes, adds the JPEG and WebP curves from Day 2 and CompressAI's `mbt2018-mean`, and computes BD-rate vs JPEG and WebP. Use leftover time to catch up.
- **Done when:** **gate M3** passes.

## Week 3 (Days 15–21): ship, verify, write up

Week 3 turns the model into something other people can run and judge, and turns your understanding into answers you can give without notes. The GPU is only needed for the remaining fine-tunes and the cross-device test.

### Day 15 — Command-line tool

- **Build:** `latentzip/cli.py` with three subcommands: `compress photo.png -q 3 -o photo.lz`, `decompress photo.lz -o out.png`, `eval photo.png -q 3` (prints bytes, bpp, PSNR, MS-SSIM). Register it as a console script in `pyproject.toml`. Bundle the 4 checkpoints (about 20 MB each) as a GitHub release download.
- **Done when:** a fresh virtual environment can `pip install` the repo and round-trip a Kodak image with one command each way.

### Day 16 — Cross-device determinism test

- **Study (CP9):** why GPU and CPU floats differ, why one wrong table index destroys every later symbol, the two levels of fix.
- **Build:** `tests/test_cross_device.py`. On Kaggle, compress all 24 Kodak images at all 4 qualities on the GPU and save the `.lz` files plus the encoded latents. Download them and decompress on the laptop CPU. Compare decoded latents bit for bit. If any fail, compute the hyper-decoder on CPU in float32 at both ends, then retest.
- **Done when:** the result is recorded as “X of 96 files decode identically”. Only claim deterministic cross-platform decoding if X = 96. The integer hyper-decoder is the stretch fix.

### Day 17 — Web demo

- **Build:** `demo/app.py` with Gradio: upload an image, choose a quality, and see the LatentZip result next to a JPEG of the same file size (binary-search JPEG quality to match bytes) in a `gr.ImageSlider`. Show bytes, bpp and PSNR for both.
- **Done when:** `python demo/app.py` runs locally and the slider shows visibly fewer JPEG block artifacts at low bpp.

### Day 18 — Speed

- **Build:** `scripts/benchmark_speed.py` times encode and decode separately per Kodak image (one warm-up run, then the mean of 10), on laptop GPU and laptop CPU, network time and coder time reported apart. Stretch: export g_a and g_s to ONNX, time with ONNX Runtime on CPU, try dynamic int8 quantisation and record the PSNR change.
- **Done when:** a speed table with device names exists, plus ONNX/int8 rows if the stretch was done.

### Day 19 — Final benchmark and figures

- **Build:** one command, `python scripts/evaluate.py --all`, regenerates everything: PSNR–bpp and MS-SSIM–bpp curves vs JPEG, WebP and CompressAI `mbt2018-mean`; BD-rate table; real vs estimated size table; a figure of one Kodak image with its latent channel and its predicted σ map.
- **Done when:** **gate M5** passes.

### Day 20 — README and repository polish

- **Build:** README with the one-line result, architecture diagram, quick start, results table and plots, and three short engineering write-ups: real vs estimated size, determinism, speed. Add a licence, a CI workflow running the tests, and remove dead code.
- **Done when:** a stranger could reproduce your Kodak numbers from the README alone.

### Day 21 — Interview readiness

- **Study:** read the How it works tab once more, then explain the whole pipeline out loud without notes: what each network does, what the loss trades off, why zeros are cheap, what the hyperprior sends, how the range coder makes a file, and why decoding can break across machines.
- **Build:** fill in the resume line on the Project overview tab with your measured BD-rate. Tick the roadmap's final readiness check.
- **Done when:** **gate M6** passes.

## Milestone gates

Each gate is a yes/no test. If a gate fails, fix it before starting the next day's build work, and use the Day 14 buffer or drop a stretch goal to recover the time.

| Gate | Day | Pass criterion | If it fails |
| --- | --- | --- | --- |
| M1 — Learned model works | 7 | Factorized model's estimated Kodak point is above the JPEG curve (higher PSNR at the same bpp); hyperprior overfits one batch | Check the loss scaling (λ·255²·MSE), the noise vs rounding switch, and aux loss |
| M2 — Real files | 12 | A `.lz` file decodes to the image, and real size is within 2% of estimated bits | Check CDF table precision, escape handling, and that z is decoded before y |
| M3 — Beats JPEG | 14 | Real-file curves for both anchors; BD-rate vs JPEG clearly negative on PSNR | Train longer, check LR drop, compare against CompressAI `mbt2018-mean` at the same λ |
| M4 — Usable and honest | 16 | CLI round-trips in a fresh environment; cross-device result recorded for 96 files | Run the hyper-decoder on CPU float32 at both ends; drop the determinism claim if still failing |
| M5 — Complete results | 19 | 4 quality levels; BD-rate vs JPEG and WebP on PSNR and MS-SSIM; demo and speed table done | Ship with 3 levels; mark the missing one as future work |
| M6 — Interview-ready | 21 | README reproducible; you can explain every section of the How it works tab without notes; resume line filled in | Re-read the sections you could not explain |

## Kaggle GPU budget

The plan needs about 55 hours of Kaggle sessions over 3 weeks, each session using both T4s, which leaves margin under the roughly 30-hour weekly quota. Measured on Day 6: one T4 runs the factorized model at 6.4 steps/s with AMP (3.8 in float32), batch 16, so about 23,000 steps per hour.

| Week | Runs | Session hours | What you get |
| --- | --- | --- | --- |
| 1 | Smoke tests and speed benchmark (2 h); factorized prior, λ = 0.013 (4 h) | about 6 | M1 evidence; measured steps/s |
| 2 | Anchors λ = 0.025 and 0.0067 in parallel, two 12-hour sessions; first fine-tune session λ = 0.013 and 0.0035 (6 h) | about 30 | 2 fully trained models, 2 fine-tunes under way |
| 3 | Finish fine-tunes, including an LR drop (6 h); cross-device encode (1 h); stretch λ = 0.0483 fine-tune (6 h) | about 13 | All 4 (or 5) quality levels; determinism test data |

Rules that protect the quota: overfit one batch on the laptop before every new Kaggle run; always launch long runs with “Save Version → Save & Run All”; checkpoint every 30 minutes; drop the learning rate 10× for the last 10% of steps. Kaggle's quota page shows whether a 2× T4 session is counted once or twice in your account, so check it after the first session and rescale this table.

## Resources by day

Everything you need to move from study to implementation, in the order you need it. Links were checked on 2026-12-12.

| Day | Resource | Use it for |
| --- | --- | --- |
| 1 | PyTorch: Learn the Basics | Tensors, autograd, Dataset, the training loop |
| 1, 2 | Kodak Lossless True Color Image Suite | The 24 test images |
| 1, 4 | DIV2K | 800 high-quality training images (academic use) |
| 1, 6 | Kaggle notebooks documentation | GPUs, sessions, saving versions, datasets |
| 2 | pytorch-msssim | MS-SSIM metric |
| 2 | bjontegaard | BD-rate with cubic interpolation |
| 3 | CompressAI and its paper | Pretrained baselines; reference implementation |
| 3 | CompressAI model zoo | Published Kodak curves; the λ for each quality |
| 3 | CS231n: Convolutional networks | Convolution, stride, channels, receptive field |
| 3 | 3Blue1Brown: Neural networks | Intuition for gradient descent and backpropagation |
| 4, 8 | MacKay, Information Theory, Inference, and Learning Algorithms (free), ch. 2, 4, 6 | Entropy, source coding, arithmetic coding |
| 5 | Ballé et al., End-to-end optimized image compression (2017) | Factorized prior, GDN, noise relaxation |
| 5, 7 | CompressAI models/google.py | Reference layer stacks for `FactorizedPrior` and `MeanScaleHyperprior` |
| 7 | Ballé et al., Variational image compression with a scale hyperprior (2018) | The hyperprior; appendix on the factorized density model |
| 7 | Minnen et al., Joint autoregressive and hierarchical priors (2018) | Mean-scale variant only |
| 9 | Witten, Neal, Cleary, “Arithmetic coding for data compression”, Communications of the ACM, 1987 | The classic explanation of arithmetic coding |
| 9 | ryg_rans | Compact entropy coder to compare against |
| 10 | CompressAI entropy_models/ | CDF quantisation, scale table, escape handling |
| 11 | pybind11 and scikit-build-core | C++ → Python bindings and the build |
| 14+ | Ballé et al., Nonlinear transform coding (2020) | Survey of the whole field; read once the model works |
| 16 | Ballé, Johnston, Minnen, “Integer networks for data compression with latent-variable models”, ICLR 2019 | Full cross-platform determinism (stretch) |
| 17 | Gradio ImageSlider | The comparison slider |
| 18 | ONNX Runtime | Faster CPU inference; int8 quantisation |
