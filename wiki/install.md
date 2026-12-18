# Install

You need Python 3.10 or newer and a C++17 compiler (`g++` or `clang++`), because the range coder is compiled during installation. A GPU is optional: everything runs on a CPU.

```bash
git clone https://github.com/dhruvkshah75/LatentZip.git
cd LatentZip
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

On a machine without an NVIDIA GPU, install the smaller CPU build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Check that it works:

```bash
latentzip compress photo.png -q 3 -o photo.lz
latentzip decompress photo.lz -o decoded.png
```

## The weights

Each quality level is its own model, in a 28 MB file called `latentzip_q1.pt` to `latentzip_q4.pt`. The first time you use a level, LatentZip looks for its file in this order:

1. `checkpoints/` and `release/` in the current folder, then in the repository;
2. `~/.cache/latentzip/`;
3. the [GitHub release](https://github.com/dhruvkshah75/LatentZip/releases), which it downloads into the cache.

To work offline, download the files yourself and put them in `~/.cache/latentzip/`.

## Optional parts

| Command | Adds |
|---|---|
| `pip install -e ".[demo]"` | The web server for the [demo](web-demo.md) |
| `pip install -e ".[dev]"` | The test tools, and the demo |
| `pip install -e ".[docs]"` | The tool that builds this website |

## If something goes wrong

**`error: command 'g++' failed`, or no compiler found.** Install one: `sudo apt install g++` on Ubuntu or Debian, `xcode-select --install` on macOS.

**`no weights for quality 3 … could not be downloaded`.** The machine is offline or the release is not reachable. Put the file in `~/.cache/latentzip/` by hand.

**Out of memory on the GPU.** Nothing to do: LatentZip notices, and runs that step on the CPU. It is slower. `--device cpu` skips the GPU from the start.
