"""Build LatentZip as one program for this computer: dist/latentzip-<system>-<machine>.

    pip install onnx                 # on top of the project's own dependencies; also needs CMake and a C++ compiler
    python standalone/build.py

It exports the released weights to ONNX, downloads ONNX Runtime (CPU) and stb, compiles standalone/main.cpp and
attaches the runtime and the models to the program.
"""

import hashlib
import platform
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import torch

from latentzip.entropy import SCALE_TABLE, gaussian_tables
from latentzip.models import MeanScaleHyperprior
from latentzip.weights import QUALITIES, load_weights

ROOT = Path(__file__).resolve().parents[1]
BUILD, DEPS = ROOT / "build" / "standalone", ROOT / "build" / "deps"
ORT = "1.32.0"
ORT_URL = "https://github.com/microsoft/onnxruntime/releases/download/v{v}/{name}"
# (system, machine) -> ONNX Runtime archive, its library, and the name of the program
TARGETS = {
    ("Linux", "x86_64"): (f"onnxruntime-linux-x64-{ORT}.tgz", "libonnxruntime.so", "linux-x64"),
    ("Linux", "aarch64"): (f"onnxruntime-linux-aarch64-{ORT}.tgz", "libonnxruntime.so", "linux-arm64"),
    ("Darwin", "arm64"): (f"onnxruntime-osx-arm64-{ORT}.tgz", "libonnxruntime.dylib", "macos-arm64"),
    ("Windows", "AMD64"): (f"onnxruntime-win-x64-{ORT}.zip", "onnxruntime.dll", "windows-x64.exe"),
}
STB = "https://raw.githubusercontent.com/nothings/stb/21866938dc8288aec83f31bb02e655a0d3847cd7/{name}"
SHA256 = {  # of the downloads; ONNX Runtime for the other systems is not pinned yet
    f"onnxruntime-linux-x64-{ORT}.tgz": "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503",
    "stb_image.h": "dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020",
    "stb_image_write.h": "5d89edc8bffd848f3e138b2a1dbec67aadbed591894bde16ade7c83dc233af9b",
}


def download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url}")
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    expected = SHA256.get(path.name)
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        sys.exit(f"{path} does not have the expected checksum: delete it and build again")
    return path


def onnxruntime(archive: str) -> Path:
    """Download and unpack ONNX Runtime; returns its folder."""
    path = download(ORT_URL.format(v=ORT, name=archive), DEPS / archive)
    out = DEPS / "ort"
    shutil.rmtree(out, ignore_errors=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
    else:
        with tarfile.open(path) as t:
            t.extractall(out, filter="data")
    return next(p.parent for p in out.rglob("include") if p.is_dir())


def side_bytes(model: MeanScaleHyperprior, z_tables) -> bytes:
    """What main.cpp's load_model reads besides the networks: the scale table, the coding tables and h_s."""
    out = bytearray(struct.pack("<64f", *SCALE_TABLE.tolist()))
    for cdfs, offsets in (gaussian_tables(), z_tables):
        out += struct.pack("<I", len(cdfs))
        for cdf, offset in zip(cdfs, offsets):
            out += struct.pack(f"<iI{len(cdf)}I", offset, len(cdf), *cdf)
    for layer in (model.h_s[0], model.h_s[2], model.h_s[4]):
        w, b = layer.weight.detach().flatten().tolist(), layer.bias.detach().tolist()
        out += struct.pack("<III", *layer.weight.shape[:2], layer.weight.shape[2])
        out += struct.pack(f"<{len(w)}fI{len(b)}f", *w, len(b), *b)
    return bytes(out)


def as_conv(deconv: torch.nn.ConvTranspose2d) -> torch.nn.Module:
    """The same 5x5 stride-2 transposed convolution as a 3x3 convolution and a pixel shuffle.

    ONNX Runtime's ConvTranspose needed 4 GB to decode 3 megapixels. Output pixel (2m+a, 2n+b) only meets the
    kernel rows 4, 2, 0 (a = 0) or 3, 1 (a = 1), so each of the four (a, b) is a small convolution of its own.
    """
    w = deconv.weight.detach().transpose(0, 1)  # (out, in, 5, 5)
    taps = (lambda k: k[..., [4, 2, 0], :], lambda k: torch.nn.functional.pad(k[..., [3, 1], :], (0, 0, 1, 0)))
    parts = [taps[b](taps[a](w).transpose(-1, -2)).transpose(-1, -2) for a in (0, 1) for b in (0, 1)]
    conv = torch.nn.Conv2d(deconv.in_channels, 4 * deconv.out_channels, 3, padding=1)
    with torch.no_grad():
        conv.weight.copy_(torch.stack(parts, dim=1).flatten(0, 1))
        conv.bias.copy_(deconv.bias.repeat_interleave(4))
    return torch.nn.Sequential(conv, torch.nn.PixelShuffle(2))


def export(quality: int) -> dict[str, bytes]:
    """The models of one quality level: three ONNX networks and the side file."""
    weights = load_weights(quality)
    model = MeanScaleHyperprior(**weights["config"])
    model.load_state_dict(weights["model"])
    model.eval()
    entries = {f"q{quality}/side": side_bytes(model, weights["z_tables"])}
    m = model.g_s[0].in_channels
    for i in (0, 2, 4, 6):
        model.g_s[i] = as_conv(model.g_s[i])
    shapes = {"g_a": (1, 3, 64, 128), "h_a": (1, m, 4, 8), "g_s": (1, m, 4, 8)}
    for name, shape in shapes.items():
        path = BUILD / f"q{quality}_{name}.onnx"
        any_size = {0: "batch", 2: "height", 3: "width"}
        torch.onnx.export(getattr(model, name), (torch.zeros(shape),), str(path), input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": any_size, "y": any_size}, opset_version=17, dynamo=False)
        entries[f"q{quality}/{name}"] = path.read_bytes()
    return entries


def attach(program: Path, entries: dict[str, bytes], out: Path) -> None:
    """The layout at the top of main.cpp."""
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(program, out)
    with out.open("ab") as f:
        index = bytearray(struct.pack("<I", len(entries)))
        for name, data in entries.items():
            index += struct.pack("<H", len(name)) + name.encode() + struct.pack("<QQ", f.tell(), len(data))
            f.write(data)
        start = f.tell()
        f.write(index + struct.pack("<Q", start) + b"LZPK")
    out.chmod(0o755)


def main():
    target = (platform.system(), platform.machine())
    if target not in TARGETS:
        sys.exit(f"no ONNX Runtime build listed for {target}")
    archive, library, name = TARGETS[target]
    BUILD.mkdir(parents=True, exist_ok=True)
    ort = onnxruntime(archive)
    for header in ("stb_image.h", "stb_image_write.h"):
        download(STB.format(name=header), DEPS / "stb" / header)

    windows = platform.system() == "Windows"
    configure = ["cmake", "-S", str(ROOT / "standalone"), "-B", str(BUILD / "cmake"), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DORT_DIR={ort.as_posix()}", f"-DSTB_DIR={(DEPS / 'stb').as_posix()}"]
    subprocess.run(configure + (["-T", "ClangCL"] if windows else []), check=True)
    subprocess.run(["cmake", "--build", str(BUILD / "cmake"), "--config", "Release", "--parallel"], check=True)
    program = BUILD / "cmake" / ("Release/latentzip.exe" if windows else "latentzip")

    entries = {"onnxruntime": (ort / "lib" / library).read_bytes()}
    for quality in QUALITIES:
        entries |= export(quality)
    out = ROOT / "dist" / f"latentzip-{name}"
    attach(program, entries, out)
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
