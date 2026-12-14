import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_crops import make_crops  # noqa: E402


def test_crops_are_exact_pixels_and_reruns_replace(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 256, size=(70, 90, 3), dtype=np.uint8)
    Image.fromarray(photo).save(src / "a.png")
    Image.fromarray(photo[:20, :20]).save(src / "tiny.png")  # smaller than a crop: skipped

    assert make_crops(src, out, per_image=5, size=32, workers=1) == 5
    first = {p.name: np.array(Image.open(p)) for p in out.glob("*.png")}
    assert len(first) == 5
    for crop in first.values():
        assert crop.shape == (32, 32, 3)
        # each crop must be a lossless window of the photo
        hits = [(y, x) for y in range(70 - 31) for x in range(90 - 31)
                if np.array_equal(photo[y:y + 32, x:x + 32], crop)]
        assert hits

    (out / "stale.png").write_bytes(b"x")
    make_crops(src, out, per_image=3, size=32, workers=2)
    second = {p.name: np.array(Image.open(p)) for p in out.glob("*.png")}
    assert sorted(second) == ["a_000.png", "a_001.png", "a_002.png"]  # old files gone, none added
    for name, crop in second.items():
        assert np.array_equal(crop, first[name])  # same seed, same crops
