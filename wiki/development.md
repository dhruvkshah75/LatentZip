# Project guide

## Layout

| Path | Contents |
|---|---|
| `latentzip/models.py`, `layers.py`, `loss.py` | The networks, GDN and the training loss |
| `latentzip/entropy.py` | Probability models and the integer tables |
| `latentzip/codec.py` | The `.lz` format: compress and decompress |
| `latentzip/weights.py`, `cli.py` | Finding weights; the command-line tool |
| `coder/` | The C++ range coder, its Python bindings and its own test |
| `scripts/` | Data, training, evaluation, benchmarks, weight export |
| `demo/` | The web demo: server, static gallery, page source in `demo/web/` |
| `wiki/`, `mkdocs.yml` | This website |
| `tests/` | The test suite |
| `docs/` | Design notes and the weekly development logs |

## Set up and test

```bash
pip install -e ".[dev]"
pytest
```

The tests use tiny models with random weights, so they need no downloads and run in about 20 seconds. Three of them use the Kodak photos or the real weights, and are skipped if those are missing.

After a change in `coder/`, run `pip install -e .` again to rebuild the extension.

## Checks before a release

```bash
python scripts/evaluate.py --all          # the results table and figures
python scripts/check_determinism.py       # must say 96 of 96 three times
python scripts/benchmark_speed.py
```

The numbers in the README and in this wiki are copied from their output.

## Build this website

```bash
pip install -e ".[docs]"
mkdocs serve                              # live preview on http://localhost:8000
mkdocs build --strict                     # writes site/
```

The website is on Vercel, at [latentzip.vercel.app](https://latentzip.vercel.app/): the demo at the top, this wiki under `/wiki/`. The *Website* workflow on GitHub builds both and deploys them, on every push to `main` that changes them, or when started by hand. By hand it is:

```bash
python demo/build_gallery.py --out public            # the demo, with its 96 files
mkdocs build --strict --site-dir public/wiki         # the wiki under it
cp vercel.json public/ && npx vercel deploy public --prod
```

The workflow needs a Vercel access token in the repository secret `VERCEL_TOKEN`, and the weights to be released first.

The same pages fill the Wiki tab on GitHub. `scripts/sync_wiki.py` converts them; its first lines show the commands. Edit the files in `wiki/`, not the pages on GitHub, or the next update overwrites the change.

## Rules worth knowing

- **The file format is frozen.** Any change to the header, the tables, the order of values or the prediction needs a new version number in `codec.py`.
- **`h_s` runs on the CPU in float64.** [Here is why](determinism.md).
- **Means and scales come from the rounded `z`**, never from `z`: the decoder only has the rounded one.
- **Pillow's `save` writes to the image object.** Give each thread its own copy.

## How it was built

Three weeks, documented day by day, with the experiments that did not work: [week 1](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week1-log.md), [week 2](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week2-log.md), [week 3](https://github.com/dhruvkshah75/LatentZip/blob/main/docs/week3-log.md).

## References

- Ballé, Laparra, Simoncelli: [End-to-end optimized image compression](https://arxiv.org/abs/1611.01704), 2017. GDN and training with noise.
- Ballé et al.: [Variational image compression with a scale hyperprior](https://arxiv.org/abs/1802.01436), 2018. The hint, and the curves for `z`.
- Minnen, Ballé, Toderici: [Joint autoregressive and hierarchical priors](https://arxiv.org/abs/1809.02736), 2018. Predicting means as well as scales.
- Ballé, Johnston, Minnen: [Integer networks for data compression](https://openreview.net/forum?id=S1zz2i0cY7), 2019. Full determinism.
