# LatentZip

A neural image codec: it turns a photo into a small `.lz` file and back, using neural networks instead of JPEG's hand-designed rules. The goal is files clearly smaller than JPEG, and roughly as small as WebP, at the same quality on the 24-image Kodak benchmark.

**Status:** scaffolding only. Nothing works yet. See the [3-week build plan](docs/3-week-plan.md).

## Planned pieces

- `latentzip/` — model (encoder, decoder, mean-scale hyperprior), entropy models, loss, metrics, codec and CLI (PyTorch)
- `coder/` — C++ range coder with pybind11 bindings
- `scripts/` — baselines, crop generation, training, evaluation, speed benchmarks
- `demo/` — Gradio comparison slider vs JPEG
- `tests/` — pytest suite
- `notebooks/` — Kaggle training notebooks

## Planned usage

```bash
latentzip compress photo.png -q 3 -o photo.lz
latentzip decompress photo.lz -o photo_out.png
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT
