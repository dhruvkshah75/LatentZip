"""The demo's server and gallery, on a tiny random-weight model."""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))

import build_gallery  # noqa: E402
import pipeline  # noqa: E402
import server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from latentzip.codec import Codec  # noqa: E402
from latentzip.entropy import factorized_tables  # noqa: E402
from latentzip.models import MeanScaleHyperprior  # noqa: E402


def photo(width=200, height=180) -> Image.Image:
    rng = np.random.default_rng(0)
    smooth = Image.fromarray(rng.integers(0, 256, (9, 10, 3), dtype=np.uint8)).resize((width, height), Image.BICUBIC)
    return Image.fromarray(np.clip(np.asarray(smooth) + rng.normal(0, 12, (height, width, 3)), 0, 255).astype(np.uint8))


@pytest.fixture(scope="module")
def codecs():
    torch.manual_seed(0)
    model = MeanScaleHyperprior(n=8, m=12)
    tables = factorized_tables(model.entropy)
    return {q: Codec(model, tables, q) for q in (1, 2, 3, 4)}


@pytest.fixture
def client(codecs, monkeypatch, tmp_path):
    photo().save(tmp_path / "kodim01.png")
    monkeypatch.setattr(server, "codecs", lambda: codecs)
    monkeypatch.setattr(server, "KODAK", tmp_path)
    return TestClient(server.app)


def test_rivals_get_the_best_quality_that_fits():
    img = photo()
    for rival, (fmt, _, high) in pipeline.RIVALS.items():
        budget = len(pipeline.encoded(img, fmt, quality=40)) + 10
        data, quality = pipeline.match_size(img, rival, budget)
        assert 40 <= quality < high and len(data) <= budget < len(pipeline.encoded(img, fmt, quality=quality + 1))
    assert pipeline.match_size(img, "jpeg", 10)[1] == 1  # nothing fits: the smallest there is


def test_rivals_do_not_disturb_each_other(codecs):
    # JPEG and WebP are searched in parallel, and Pillow keeps save options on the image object
    img = photo(900, 700)
    for _ in range(5):
        result = pipeline.describe(img, codecs[1], "test", png_bytes=1)
        for rival in pipeline.RIVALS:
            expected, setting = pipeline.match_size(img, rival, len(result["lz"]))
            assert result["images"][rival] == expected and result["stats"][rival]["setting"] == setting


def test_upload_then_open_the_file_again(client):
    buf = io.BytesIO()
    photo().convert("RGBA").save(buf, "PNG")
    r = client.post("/api/compress", files={"file": ("a.png", buf.getvalue())}, data={"quality": 2}).json()
    assert (r["width"], r["height"], r["quality"], r["scaled_from"]) == (200, 180, 2, None)
    assert set(r["images"]) == {"decoded", "original", "jpeg", "webp"}
    assert r["maps"]["bits"]["cols"] == 16 and r["maps"]["bits"]["across"] == 200 / 16
    lz = base64.b64decode(r["lz"].split(",")[1])
    assert len(lz) == r["stats"]["latentzip"]["bytes"] == sum(r["file"][k] for k in ("header_bytes", "z_bytes", "y_bytes"))
    again = client.post("/api/decompress", files={"file": ("a.lz", lz)}).json()
    assert again["images"]["decoded"] == r["images"]["decoded"]


def test_bad_uploads_get_a_message(client):
    post = lambda path, data, **form: client.post(path, files={"file": ("x", data)}, data=form)
    assert post("/api/compress", b"hello", quality=1).status_code == 415
    assert "damaged" in post("/api/decompress", b"LZ01" + bytes([1]) + bytes(60)).json()["detail"]
    assert client.get("/kodak/..%2fsecret/original.png").status_code == 404
    buf = io.BytesIO()
    Image.new("1", (12000, 9000)).save(buf, "PNG")  # tiny file, 108 megapixels
    assert post("/api/compress", buf.getvalue(), quality=1).status_code == 413
    Image.new("L", (3000, 30)).save(buf := io.BytesIO(), "PNG")
    scaled = post("/api/compress", buf.getvalue(), quality=1).json()
    assert scaled["scaled_from"] == [3000, 30] and scaled["width"] == 2048


def test_gallery_holds_what_the_server_sends(client, codecs, tmp_path):
    build_gallery.build_image(tmp_path / "kodim01.png", {3: codecs[3]}, "test", tmp_path / "out")
    static = json.loads((tmp_path / "out/kodak/kodim01/q3.json").read_text())
    live = client.get("/kodak/kodim01/q3.json").json()
    assert static["stats"] == live["stats"] and static["maps"] == live["maps"] and static.keys() == live.keys()
    for path in [*static["images"].values(), static["lz"], "kodak/kodim01/thumb.jpg"]:
        assert (tmp_path / "out" / path).stat().st_size > 0
    assert client.get("/").status_code == 200  # the built page is in the repository
