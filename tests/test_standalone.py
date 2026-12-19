"""The one-file program (standalone/build.py) against the Python codec. Skipped until it is built."""

import platform
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latentzip.codec import Codec, compress, decompress, load_image, tensor_to_image

PROGRAMS = sorted((Path(__file__).resolve().parents[1] / "dist").glob("latentzip-*"))
pytestmark = pytest.mark.skipif(not PROGRAMS or platform.system() == "Windows", reason="standalone program not built")


def run(*args, check=True):
    return subprocess.run([PROGRAMS[0], *map(str, args)], check=check, capture_output=True, text=True)


def photo(path, **save):
    y, x = np.mgrid[0:90, 0:150]  # not square and not a multiple of 64
    Image.fromarray(np.stack([x + y, 2 * y, x], axis=2).astype(np.uint8)).save(path, **save)
    return path


@pytest.fixture(scope="module")
def codec():
    return Codec.load(3)


def pixels(x):
    return np.array(tensor_to_image(x), dtype=int)


def test_both_read_each_others_files(tmp_path, codec):
    src = photo(tmp_path / "photo.png")
    run("compress", src, "-o", tmp_path / "c.lz")
    theirs = (tmp_path / "c.lz").read_bytes()
    (tmp_path / "py.lz").write_bytes(compress(load_image(src), codec))
    run("decompress", tmp_path / "py.lz", "-o", tmp_path / "out.png")
    ours = np.array(Image.open(tmp_path / "out.png"), dtype=int)
    assert np.abs(ours - pixels(decompress((tmp_path / "py.lz").read_bytes(), {3: codec}))).max() <= 2
    assert pixels(decompress(theirs, {3: codec})).shape == (90, 150, 3)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_rotation(tmp_path, codec, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    src = photo(tmp_path / "photo.jpg", exif=exif, quality=95)
    run("compress", src, "-o", tmp_path / "c.lz")
    got = pixels(decompress((tmp_path / "c.lz").read_bytes(), {3: codec}))
    want = pixels(decompress(compress(load_image(src), codec), {3: codec}))
    assert got.shape == want.shape
    assert np.abs(got - want).mean() < 2  # the two JPEG readers differ slightly


def test_dropped_file_never_overwrites(tmp_path):
    src = photo(tmp_path / "photo.png")
    before = src.read_bytes()
    run(src)
    run(tmp_path / "photo.lz")
    assert src.read_bytes() == before
    assert (tmp_path / "photo-2.png").exists()


@pytest.mark.parametrize("data", [b"", b"LZ01", b"LZ01" + bytes(40), b"not a photo"])
def test_bad_input_is_an_error_not_a_crash(tmp_path, data):
    (tmp_path / "bad.lz").write_bytes(data)
    result = run("decompress", tmp_path / "bad.lz", check=False)
    assert result.returncode == 1 and result.stderr.startswith("latentzip: ")
