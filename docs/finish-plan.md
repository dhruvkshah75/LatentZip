# LatentZip: finish the project (brief for a coding agent)

You are finishing LatentZip, a neural image codec written from scratch in PyTorch and C++. The models are **trained and frozen**. What is missing is everything that turns them into a real codec: real `.lz` files, real file sizes, tests, a CLI, a polished web demo, speed numbers and an updated README. Work through the tasks below in order. Each one ends with a "Done when" check. Do not start a task until the one before it passes.

Read these first, in this order: `README.md`, `latentzip/models.py`, `latentzip/entropy.py`, `coder/range_coder.h`, `coder/range_coder.cpp`, `scripts/evaluate.py`, `docs/week2-log.md` (the Day 10 section describes the integer tables and the escape code in detail), `docs/3-week-plan.md` (Days 11–21 are the original plan for this work).

---

## Ground rules

- **Do not change the networks or retrain anything.** `models.py` architecture, `loss.py` and `scripts/train.py` stay as they are, apart from bug fixes you report. The four trained checkpoints in `checkpoints/` are the models.
- **Baselines are JPEG and WebP only.** Do not add CompressAI or any other learned codec as a baseline, a dependency of the codec, or a comparison point. (`compressai` is only in the `dev` extras; do not use it in new code.)
- **Keep the existing style.** Short modules, docstrings that say what goes in and what comes out (with shapes), comments that explain *why*. Match the tone of the existing code and logs.
- **Commit after every task** with a clear message, in the style of the existing history (`git log --oneline`). Do not push, publish a release or create anything on GitHub without asking the user first.
- **There are uncommitted changes** (`.gitignore`, `notebooks/try_hyperprior.ipynb`, deleted `data/.gitkeep`). Look at them before your first commit and commit them separately if they look intentional; ask if unsure.
- `data/`, `checkpoints/`, `runs/`, `results/`, `build/`, `*.pt` and `*.lz` are gitignored. Generated figures that the README needs go in `docs/images/` (tracked).
- All tests must pass (`pytest`) after every task, including in CI (Ubuntu, CPU-only PyTorch, Python 3.11).
- Kodak images are in `data/kodak/` (24 PNGs). JPEG/WebP curves are in `results/baselines_kodak.csv`. Some extra test photos: `data/test_photo_1.jpg`, `data/test_photo_2.jpg`, `data/image.png`.

## How the codec works (what you are wiring up)

```
x (3, H, W) --pad to multiple of 64--> g_a --> y (192, H/16, W/16)
y --h_a--> z (128, H/64, W/64) --round--> z_hat
z_hat --h_s--> means, scales (each 192, H/16, W/16)
k = round(y - means)          # integers actually stored for y
index = scale_index(scales)   # which of the 64 Gaussian tables codes each value of k
decoder: y_hat = k + means --g_s--> x_hat, crop back to (H, W)
```

- `MeanScaleHyperprior` in `models.py` has `g_a`, `g_s`, `h_a`, `h_s`, `entropy` (a `FactorizedDensity` with one learned CDF per z channel) and `gaussian`.
- `entropy.py` already has `SCALE_TABLE` (64 sigmas), `scale_index(scales)` and `gaussian_tables()` returning `(cdfs, offsets)`: the 64 integer tables for k, 16-bit precision, each slot >= 1, one escape slot.
- `coder/range_coder.h` already has `CdfTable {cdf, offset}`, `encode_with_tables(values, indexes, tables) -> bytes` and `decode_with_tables(bytes, indexes, tables) -> values`. Out-of-range values go through the escape slot plus a bypass code, so any int32 round-trips. It is tested in C++ only (`coder/test_range_coder.cpp`, run by `tests/test_range_coder.py`).
- Today, every size in the README is **estimated**: the sum of −log2(likelihood). Nothing writes a real file yet.

---

## Task 1: Python bindings for the range coder

- Add `coder/bindings.cpp` using pybind11, building a module `latentzip._coder` with:
  - `encode(values: int32 array, indexes: int32 array, cdfs: list[list[int]] or packed array, offsets: int32 array) -> bytes`
  - `decode(data: bytes, indexes: int32 array, cdfs, offsets) -> int32 numpy array`
  - Build the `CdfTable` vector once per call. If speed needs it, add a small `Tables` class that is constructed once and reused (preferred: the 64 Gaussian tables and the z tables are fixed per model).
- Build it from `pyproject.toml` so `pip install -e ".[dev]"` compiles it. Simplest: setuptools + `pybind11.setup_helpers.Pybind11Extension` in a small `setup.py`, with `pybind11` added to `[build-system].requires`. Compile with `-O2 -std=c++17`.
- Release the GIL around encode/decode.
- Tests (`tests/test_coder.py`): 1,000 random round trips with random tables and table indexes, including values far outside the tables (escape) and INT32_MIN/INT32_MAX; round trip of the real `gaussian_tables()`; output size within 1% of the entropy of the tables for a large sample.
- Update CI so the extension builds there (g++ is available on ubuntu-latest).

**Done when:** `python -c "import latentzip._coder"` works after `pip install -e .`, all tests pass locally and in a clean venv.

## Task 2: integer tables for z

z is coded first and has nothing to predict it from, so it uses the learned `FactorizedDensity` (`model.entropy`): one table per z channel (128 tables), and the table index of each z value is its channel number.

- Add `factorized_tables(density, precision=16) -> (cdfs, offsets)` in `entropy.py`:
  - For each channel, evaluate the learned likelihood over a wide integer range (e.g. −512…512, widen if needed), **on CPU in float64**, and keep the smallest contiguous range that holds all but ~1e-9 of the mass. Remaining mass goes to the escape slot.
  - Turn probabilities into integer counts with exactly the same method `gaussian_tables()` uses (every slot >= 1, total 2^16, leftovers to the most likely slot), and store as running totals. Reuse that code instead of duplicating it.
- These tables must be **identical** on encoder and decoder. Do not rebuild them independently on each machine at decode time: compute them once per checkpoint and store them in the exported weights file (Task 5). Until then, cache them next to the checkpoint.
- Tests: every table sums to 2^16, every slot >= 1, the extra cost against the float likelihood is small (report it), two builds are identical.

**Done when:** tables exist for all four quality levels and the tests pass.

## Task 3: the `.lz` file format, `compress()` and `decompress()`

Implement in `latentzip/codec.py` (keep `load_image` / `tensor_to_image`):

- `compress(x, model, tables) -> bytes` and `decompress(data, models) -> x_hat` (models keyed by quality), plus convenience wrappers that take file paths and a quality number 1–4.
- **Encoder:** pad to a multiple of 64 (use `pad_to` from `models.py`), `y = g_a(x)`, `z = h_a(y)`, `z_hat = round(z)`, code `z_hat` with the z tables (index = channel), then `means, scales = h_s(z_hat)` — **from z_hat, never z** — `k = round(y − means)`, `index = scale_index(scales)`, code `k` with the 64 Gaussian tables.
- **Determinism rule:** run `h_s` (and the scale_index on its output) **on CPU in float32 on both ends**, even if `g_a`/`g_s` run on GPU. A one-ulp difference in a scale can flip its table index, after which every following value decodes as garbage. A small difference in `means` only shifts the reconstruction slightly, so `g_s` may run on GPU.
- **Header** (little-endian, fixed size): magic `LZ01`; format version (1 byte); quality 1–4 (1 byte); original height and width (uint32 each); byte length of the z stream and the y stream (uint32 each); CRC32 of the payload. Then the z stream, then the y stream. Reject bad magic, unknown version and CRC mismatch with clear errors.
- **Decoder:** read header, decode `z_hat` (its shape follows from H and W), run `h_s` on CPU float32, compute the same indexes, decode `k`, `y_hat = k + means`, `g_s`, crop to (H, W), clamp to [0, 1].
- Handle any image size (tiny ones too, e.g. 1×1 and 65×33), grayscale and RGBA input (convert to RGB, as `load_image` already does).
- Tests (`tests/test_codec.py`), using tiny random-weight models so CI needs no checkpoints: round trip gives back exactly the same `k` and `z_hat`; header parsing; odd sizes; corrupted file raises. Mark tests that need real checkpoints with a skip if the files are missing.

**Done when:** a Kodak image becomes a `.lz` file and back, and on all 24 Kodak images the real file size is within 2% of the estimated bits at every quality. Record the per-quality gap.

## Task 4: bit-exact and cross-device checks

- `scripts/check_determinism.py`: for all 24 Kodak images × 4 qualities (96 files):
  1. Same machine: decoded `z_hat` and `k` equal the encoder's exactly.
  2. Cross device: encode with `g_a` on the laptop GPU (CUDA, it has ~4 GB VRAM; process one image at a time), decode with everything on CPU. Compare decoded latents bit for bit.
  - Print and save "X of 96 files decode identically" for each check.
- If any file fails, find out why (log the first mismatching position and its scale index on both sides), fix it, and retest. Only write "decodes identically on CPU and GPU" in the README if X = 96.

**Done when:** the results are recorded in the log (Task 9) and the README states exactly what was verified.

## Task 5: release weights and the CLI

- `scripts/export_weights.py`: from each checkpoint in `checkpoints/hyperprior_q{1..4}_lambda*.pt`, write `latentzip_q{N}.pt` containing only: float32 model weights, quality, λ, model config, the z tables and a format version. Drop the optimizer and scaler state (files go from ~84 MB to ~28 MB). Write them to a `release/` folder (gitignored).
- Weight loading: look in `checkpoints/`, then in `~/.cache/latentzip/`; if missing, download from the GitHub release URL (`https://github.com/dhruvkshah75/LatentZip/releases/download/v0.1.0/latentzip_q{N}.pt`) with a progress message. Prepare the `gh release create` command for the user but **do not run it**; ask first.
- `latentzip/cli.py` (console script `latentzip` is already registered):
  - `latentzip compress photo.png -q 3 -o photo.lz`
  - `latentzip decompress photo.lz -o photo.png`
  - `latentzip eval photo.png -q 3` → bytes, bpp, PSNR, MS-SSIM, estimated vs real size, encode/decode time
  - `--device auto|cpu|cuda`, sensible defaults for output names, helpful errors.
- Tests for argument parsing and an end-to-end round trip (skipped without weights).

**Done when:** in a fresh venv, `pip install` of the repo plus one command each way round-trips a Kodak image.

## Task 6: real rate–distortion results

- Rewrite `scripts/evaluate.py` so `python scripts/evaluate.py --all` regenerates every result from scratch using **real `.lz` sizes**:
  - per-quality table: bpp (real), bpp (estimated), gap %, PSNR, MS-SSIM;
  - BD-rate (Bjøntegaard delta rate, `bjontegaard` package, cubic) of LatentZip against JPEG and against WebP, on PSNR and on MS-SSIM. If `results/baselines_kodak.csv` lacks MS-SSIM, extend `scripts/baselines.py` to compute it and rerun;
  - figures saved to `docs/images/`: PSNR–bpp and MS-SSIM–bpp curves (LatentZip, JPEG, WebP), and one Kodak image shown with one latent channel of y, the predicted scale map and a **bits-per-location heatmap** (where the file spends its bits).
- Keep the old estimated-bits mode behind a flag.

**Done when:** one command produces all tables and figures, and the numbers are consistent with the current estimated results.

## Task 7: speed benchmark

- `scripts/benchmark_speed.py`: per Kodak image, one warm-up then the mean of 10 runs; encode and decode timed separately; network time and range-coder time reported apart; on the laptop CPU and laptop GPU, with the device names printed (CPU model, GPU name). Save a markdown table to `results/` and copy it into the README.
- Optional, only if everything else is done: ONNX Runtime CPU timings for `g_a`/`g_s`.

**Done when:** a speed table with device names exists.

## Task 8: the web demo (the most visible part — make it excellent)

**No Gradio, Streamlit, Tkinter or any default-looking Python UI.** Build a real web app with a custom frontend that looks like a polished product page and *shows how the codec works*, not just before/after images. Someone who opens it should understand in one minute what LatentZip does and why it beats JPEG.

**Architecture**
- Backend: a small FastAPI app (`demo/server.py`) that loads the four models once and exposes JSON endpoints: compress an uploaded image at a quality (returns the `.lz` bytes, the decoded image, stats, and the visualisation maps), decompress an uploaded `.lz`, and produce JPEG and WebP versions **at the same file size** (binary-search their quality until the size is as close as possible without exceeding the `.lz` size).
- Frontend: in `demo/web/`, Vite + TypeScript (React or Svelte, your choice) or well-structured vanilla TS. Built assets are served by FastAPI, so `python demo/server.py` (or `latentzip demo`) starts everything on one port. Document the `npm` build step; commit the built assets or build them on install, whichever keeps "clone and run" simplest.
- Add a `Dockerfile` so the demo can be hosted on Hugging Face Spaces (Docker Space). Do not deploy it; give the user the steps.
- Also produce a **static gallery mode**: precompute the 24 Kodak images at all 4 qualities (decoded PNGs, JPEG/WebP at matched size, maps, stats as JSON) so the same frontend can run with no backend on GitHub Pages. Upload/compress features are hidden in that mode.

**What it must show**
1. **Hero:** one line on what LatentZip is, the headline result (BD-rate vs JPEG and WebP from Task 6), and a big interactive comparison immediately below.
2. **Comparison viewer:** pick a Kodak image or upload your own; quality 1–4 control. A draggable split slider between LatentZip and JPEG (and a toggle to WebP) **at the same file size**. A synced zoom lens / pixel-peeping zoom (2×–8×, nearest-neighbour) so block artifacts are obvious. Stats under each side: bytes, bpp, PSNR, MS-SSIM, compression ratio vs the PNG.
3. **"Inside the codec" walkthrough:** an animated step-by-step pipeline for the current image: original → latent y (one channel as a heatmap, plus "192 channels at 1/16 size") → hint z → predicted means and scales maps → **bit-cost heatmap** over the image (where the bits go: edges and texture cost bits, flat sky costs almost nothing) → bytes of the `.lz` file (show the header fields and the z/y stream lengths) → decoded image. Each step has one or two plain-English sentences. This is the part that explains the project in an interview.
4. **Rate–distortion chart:** interactive (hover for values) PSNR–bpp curves for LatentZip, JPEG and WebP on Kodak, with the current image's point highlighted.
5. **Files:** download the `.lz`; drag a `.lz` back in to decode it.
6. Encode/decode timings and the device used.

**Design bar**
- Looks like a modern product/research demo page: clear typography, generous spacing, a restrained colour palette, dark and light themes, smooth but subtle transitions, responsive down to a phone width, keyboard-accessible controls, loading states while the server works, friendly error messages (too large an image, wrong file type).
- Large uploads: downscale anything above ~2048 px on the longest side (tell the user) so the laptop GPU's 4 GB and CPU fallback stay fast.
- No placeholder text, no default component-library look, no unexplained jargon on screen.
- Check it in a real browser (screenshots at desktop and phone widths) and fix anything that looks off before calling it done.

**Done when:** `python demo/server.py` serves the full app locally, every feature above works on Kodak and on an uploaded photo, the static gallery build works with no backend, and screenshots of both widths are saved to `docs/images/demo-*.png` for the README.

## Task 9: logs, README and cleanup

- `docs/week3-log.md` in the same style as the week 1 and 2 logs: what was built, measured numbers, real vs estimated sizes, the determinism result, speed table, and anything that went wrong and how it was fixed.
- README: one-line result with real numbers; results table with real sizes and BD-rates (PSNR and MS-SSIM, vs JPEG and WebP); figures; demo screenshot and how to run it (local, Docker, gallery link placeholder); quick start using the CLI and released weights; short write-ups on real vs estimated size, determinism and speed; updated roadmap and project layout. Remove the "Status: not connected yet" note. Someone who has never seen the repo should be able to reproduce the Kodak numbers from the README alone.
- Update `notebooks/try_hyperprior.ipynb` to use the real codec (real file size) and keep its outputs cleared.
- Remove dead code and stubs that are no longer needed (for example the old `demo/app.py` stub). Make sure CI is green.

**Done when:** a stranger could clone, install, download the weights, compress and decompress an image, run the demo and reproduce the results table from the README.

---

## Not part of this brief (leave for the user)

- Any retraining, including the optional fifth quality level (λ = 0.0483).
- The integer hyper-decoder for full determinism (only consider it if Task 4 fails and the CPU-float32 fix does not solve it; ask first).
- Pushing, publishing the GitHub release, deploying the demo.

## Final report to the user

When everything is done, give a short summary: what was built, the real numbers (bpp, PSNR, MS-SSIM, BD-rates, real vs estimated gap, X of 96, speed), anything that did not work or was skipped, and the exact commands they need to run to publish the weights and deploy the demo.
