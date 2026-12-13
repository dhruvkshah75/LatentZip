from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from latentzip.codec import load_image, tensor_to_image

KODAK = Path(__file__).resolve().parents[1] / "data" / "kodak" / "kodim01.png"


def roundtrip(src: Path, dst: Path) -> None:
    tensor_to_image(load_image(src)).save(dst, format="PNG")
    with Image.open(src) as a, Image.open(dst) as b:
        assert np.array_equal(np.array(a.convert("RGB")), np.array(b.convert("RGB")))


def test_roundtrip_random(tmp_path):
    # every uint8 value, odd non-square size: catches truncation and H/W swaps
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
    arr.flat[:256] = np.arange(256, dtype=np.uint8)
    src = tmp_path / "src.png"
    Image.fromarray(arr).save(src)
    roundtrip(src, tmp_path / "out.png")


def test_rounds_not_truncates(tmp_path):
    # decoder outputs land near, not on, k/255; x/255*255 alone is exact in float32
    arr = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    Image.fromarray(arr).save(tmp_path / "ramp.png")
    x = load_image(tmp_path / "ramp.png") - 1e-4
    assert np.array_equal(np.array(tensor_to_image(x)), arr)


@pytest.mark.skipif(not KODAK.exists(), reason="Kodak not downloaded (data/ is gitignored)")
def test_roundtrip_kodak(tmp_path):
    roundtrip(KODAK, tmp_path / "out.png")
    assert load_image(KODAK).shape == (1, 3, 512, 768)
